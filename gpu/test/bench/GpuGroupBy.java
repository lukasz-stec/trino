/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package bench;

import io.trino.operator.gpu.GpuAggregation;
import io.trino.operator.gpu.GpuAggregation.Input;
import io.trino.operator.gpu.GpuAggregation.Output;
import io.trino.operator.gpu.GpuAggregation.Step;
import io.trino.spi.Page;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.OptionalInt;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

/**
 * Runs the GpuAggregation of the Trino fork without Trino: `drivers` threads add pages (key, value),
 * then read the result (key, count(*), sum(value), count(value)).
 */
public final class GpuGroupBy
{
    public static final List<Output> ALL_OUTPUTS = List.of(Output.KEY, Output.COUNT_ROWS, Output.SUM, Output.COUNT_VALUES);

    /** Pages (key, value) */
    public static final Input RAW = new Input(0, OptionalInt.empty(), OptionalInt.empty(), OptionalInt.of(1));

    private GpuGroupBy() {}

    /** One step with separate threads for input and output, as in Trino. Returns the output */
    public static List<Page> runStep(Step step, Input channels, List<Page> input, List<Output> outputs, double maxUniqueRatio, ExecutorService executor, int threads)
            throws Exception
    {
        GpuAggregation aggregation = new GpuAggregation(step, channels, outputs, maxUniqueRatio);
        try {
            AtomicInteger next = new AtomicInteger();
            List<Page> result = Collections.synchronizedList(new ArrayList<>());
            List<Future<?>> running = new ArrayList<>();
            for (int i = 0; i < threads; i++) {
                GpuAggregation.Sink sink = aggregation.createSink();
                running.add(executor.submit(() -> {
                    for (int p = next.getAndIncrement(); p < input.size(); p = next.getAndIncrement()) {
                        sink.addPage(input.get(p));
                        while (!sink.needsInput()) {
                            sink.waitForSpace().get();
                        }
                    }
                    sink.finish();
                    return null;
                }));
                GpuAggregation.Source source = aggregation.createSource();
                running.add(executor.submit(() -> {
                    while (!source.isFinished()) {
                        aggregation.waitForOutput().get();
                        Page page = source.nextPage();
                        if (page != null) {
                            result.add(page);
                        }
                    }
                    return null;
                }));
            }
            aggregation.noMoreSinks();
            for (Future<?> future : running) {
                future.get();
            }
            return result;
        }
        finally {
            aggregation.close();
        }
    }

    public static void run(List<Page> input, List<Output> outputs, ExecutorService executor, List<? extends Consumer<Page>> consumers)
            throws Exception
    {
        GpuAggregation aggregation = new GpuAggregation(Step.SINGLE, RAW, outputs, 1);
        try {
            AtomicInteger next = new AtomicInteger();
            List<Future<?>> running = new ArrayList<>();
            List<GpuAggregation.Sink> sinks = new ArrayList<>();
            for (int d = 0; d < consumers.size(); d++) {
                sinks.add(aggregation.createSink());
            }
            aggregation.noMoreSinks();
            for (int d = 0; d < consumers.size(); d++) {
                GpuAggregation.Sink sink = sinks.get(d);
                Consumer<Page> consumer = consumers.get(d);
                running.add(executor.submit(() -> {
                    for (int i = next.getAndIncrement(); i < input.size(); i = next.getAndIncrement()) {
                        sink.addPage(input.get(i));
                        while (!sink.needsInput()) {
                            sink.waitForSpace().get();
                        }
                    }
                    sink.finish();
                    aggregation.waitForResult().get();
                    GpuAggregation.Source source = aggregation.createSource();
                    while (!source.isFinished()) {
                        Page page = source.nextPage();
                        if (page != null) {
                            consumer.accept(page);
                        }
                    }
                    return null;
                }));
            }
            for (Future<?> future : running) {
                future.get();
            }
        }
        finally {
            aggregation.close();
        }
    }
}
