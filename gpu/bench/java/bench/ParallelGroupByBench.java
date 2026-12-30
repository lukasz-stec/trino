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

import com.google.common.collect.ImmutableList;
import io.airlift.units.DataSize;
import io.trino.Session;
import io.trino.metadata.TestingFunctionResolution;
import io.trino.operator.DriverContext;
import io.trino.operator.FlatHashStrategyCompiler;
import io.trino.operator.HashAggregationOperator.HashAggregationOperatorFactory;
import io.trino.operator.NullSafeHashCompiler;
import io.trino.operator.Operator;
import io.trino.operator.PipelineContext;
import io.trino.operator.TaskContext;
import io.trino.operator.aggregation.AggregatorFactory;
import io.trino.operator.aggregation.TestingAggregationFunction;
import io.trino.operator.aggregation.builder.FusedAggregationCompiler;
import io.trino.operator.aggregation.partial.PartialAggregationController;
import io.trino.operator.exchange.LocalExchange;
import io.trino.operator.exchange.LocalExchange.LocalExchangeSinkFactory;
import io.trino.operator.exchange.LocalExchangeSink;
import io.trino.operator.exchange.LocalExchangeSource;
import io.trino.operator.gpu.GpuAggregation.Output;
import io.trino.spi.Page;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.type.TypeOperators;
import io.trino.sql.planner.plan.AggregationNode.Step;
import io.trino.sql.planner.plan.PlanNodeId;
import io.trino.testing.TestingTaskContext;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Consumer;

import static io.airlift.units.DataSize.Unit.GIGABYTE;
import static io.airlift.units.DataSize.Unit.MEGABYTE;
import static io.trino.memory.context.AggregatedMemoryContext.newSimpleAggregatedMemoryContext;
import static io.trino.spi.type.BigintType.BIGINT;
import static io.trino.sql.analyzer.TypeDescriptorProvider.fromTypes;
import static io.trino.sql.planner.SystemPartitioningHandle.FIXED_HASH_DISTRIBUTION;
import static io.trino.testing.TestingSession.testSessionBuilder;

/**
 * SELECT key, count(*), sum(value) GROUP BY key on all threads, with Trino's operators:
 * <pre>
 *   partial   HashAggregationOperator(PARTIAL) -> LocalExchange (hash) -> HashAggregationOperator(FINAL)
 *             Trino's default. The partial step turns itself off when it does not reduce the rows
 *   raw       LocalExchange (hash) -> HashAggregationOperator(SINGLE): every row changes threads
 *   presplit  HashAggregationOperator(SINGLE) on rows that were split before the clock started
 *   gpu       GpuAggregation: the threads only copy pages to the GPU and the result back
 * </pre>
 * One call is the whole query, including the result pages. JMH uses one thread, which starts the workers.
 */
@State(Scope.Benchmark)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@BenchmarkMode(Mode.AverageTime)
@Fork(value = 1, jvmArgs = {"-Xms14g", "-Xmx14g", "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED"})
@Warmup(iterations = 4, time = 1)
@Measurement(iterations = 5, time = 1)
public class ParallelGroupByBench
{
    // Trino's defaults: TaskManagerConfig, OptimizerConfig
    private static final DataSize MAX_PARTIAL_MEMORY = DataSize.of(16, MEGABYTE);
    private static final DataSize EXCHANGE_BUFFER = DataSize.of(128, MEGABYTE);
    private static final double UNIQUE_ROWS_RATIO = 0.8;
    private static final int EXPECTED_GROUPS = 10_000;

    private static final TypeOperators TYPE_OPERATORS = new TypeOperators();
    private static final NullSafeHashCompiler HASH_COMPILER = new NullSafeHashCompiler(TYPE_OPERATORS);
    private static final FlatHashStrategyCompiler FLAT_COMPILER = new FlatHashStrategyCompiler(TYPE_OPERATORS, HASH_COMPILER);
    private static final FusedAggregationCompiler FUSED_COMPILER = new FusedAggregationCompiler();
    private static final Session SESSION = testSessionBuilder().build();

    @Param("100000000")
    public long rows;
    @Param("1000000")
    public long groups;
    @Param("8192")
    public int pageRows;
    @Param({"partial", "raw", "presplit", "gpu"})
    public String mode;
    /** Drivers per stage = hash partitions (Trino: task.concurrency, by default the physical cores) */
    @Param("8")
    public int drivers;
    /**
     * false: each thread runs one driver of both stages in turn, so threads = drivers.
     * true: every driver has its own thread, so threads = 2 * drivers (what Trino does with enough CPUs)
     */
    @Param("false")
    public boolean threadPerDriver;

    private List<Page> pages;
    private long cpuTime;
    private int queries;
    private List<List<Page>> splitPages;
    private TestingAggregationFunction count;
    private TestingAggregationFunction sum;
    private ExecutorService workers;
    private ExecutorService notifications;
    private ScheduledExecutorService scheduled;

    private static long fmix64(long k)
    {
        k ^= k >>> 33;
        k *= 0xff51afd7ed558ccdL;
        k ^= k >>> 33;
        k *= 0xc4ceb9fe1a85ec53L;
        k ^= k >>> 33;
        return k;
    }

    private static Page page(long[] keys, long[] values, int n)
    {
        return new Page(new LongArrayBlock(n, Optional.empty(), keys), new LongArrayBlock(n, Optional.empty(), values));
    }

    @Setup
    public void setup()
            throws Exception
    {
        pages = new ArrayList<>();
        splitPages = new ArrayList<>();
        boolean presplit = mode.equals("presplit");
        long[][] splitKeys = new long[drivers][pageRows];
        long[][] splitValues = new long[drivers][pageRows];
        int[] splitSizes = new int[drivers];
        for (int d = 0; d < drivers; d++) {
            splitPages.add(new ArrayList<>());
        }
        for (long from = 0; from < rows; from += pageRows) {
            int n = (int) Math.min(pageRows, rows - from);
            long[] keys = new long[n];
            long[] values = new long[n];
            for (int j = 0; j < n; j++) {
                long i = from + j;   // genData() in groupby_common.cuh, bit for bit
                double u = (fmix64(i + 0x9E3779B97F4A7C15L) >>> 11) * 0x1.0p-53;
                long idx = Math.min((long) (u * (double) groups), groups - 1);
                keys[j] = fmix64(idx + 0x5851F42D4C957F2DL) & Long.MAX_VALUE;
                values[j] = Long.remainderUnsigned(fmix64(i ^ 0xD1B54A32D192ED03L), 1000);
                if (presplit) {
                    // the hash table uses the low bits of a similar hash, so split by the high ones
                    int d = (int) ((fmix64(keys[j]) >>> 40) % drivers);
                    splitKeys[d][splitSizes[d]] = keys[j];
                    splitValues[d][splitSizes[d]++] = values[j];
                    if (splitSizes[d] == pageRows) {
                        splitPages.get(d).add(page(splitKeys[d], splitValues[d], pageRows));
                        splitKeys[d] = new long[pageRows];
                        splitValues[d] = new long[pageRows];
                        splitSizes[d] = 0;
                    }
                }
            }
            if (!presplit) {
                pages.add(page(keys, values, n));
            }
        }
        for (int d = 0; d < drivers; d++) {
            if (splitSizes[d] > 0) {
                splitPages.get(d).add(page(splitKeys[d], splitValues[d], splitSizes[d]));
            }
        }

        TestingFunctionResolution functions = new TestingFunctionResolution();
        count = functions.getAggregateFunction("count", ImmutableList.of());
        sum = functions.getAggregateFunction("sum", fromTypes(BIGINT));
        workers = Executors.newFixedThreadPool(2 * drivers);
        notifications = Executors.newCachedThreadPool();
        scheduled = Executors.newScheduledThreadPool(1);

        long[] check = run(true);
        if (check[1] != rows) {
            throw new IllegalStateException("counted " + check[1] + " rows of " + rows);
        }
        System.out.println("CHECK rows=%d keys=%d %s groups=%d checksums %016x %016x (%d rows exchanged)"
                .formatted(rows, groups, mode, check[0], check[2], check[3], check[4]));
    }

    private static long processCpuTime()
    {
        return ((com.sun.management.OperatingSystemMXBean) java.lang.management.ManagementFactory.getOperatingSystemMXBean()).getProcessCpuTime();
    }

    @Setup(Level.Iteration)
    public void startIteration()
    {
        queries = 0;
        cpuTime = processCpuTime();
    }

    /** CPU time of all threads, including garbage collection and waiting for the GPU */
    @TearDown(Level.Iteration)
    public void endIteration()
    {
        System.out.println("CPUTIME %.3f".formatted((processCpuTime() - cpuTime) / (double) queries / rows));
    }

    @TearDown
    public void tearDown()
    {
        workers.shutdownNow();
        notifications.shutdownNow();
        scheduled.shutdownNow();
    }

    private HashAggregationOperatorFactory aggregation(int id, Step step, List<AggregatorFactory> functions)
    {
        boolean partial = step == Step.PARTIAL;
        return new HashAggregationOperatorFactory(
                id,
                new PlanNodeId("aggregation" + id),
                ImmutableList.of(BIGINT),
                ImmutableList.of(0),
                ImmutableList.of(),
                step,
                functions,
                OptionalInt.empty(),
                EXPECTED_GROUPS,
                partial ? Optional.of(MAX_PARTIAL_MEMORY) : Optional.empty(),
                FLAT_COMPILER,
                FUSED_COMPILER,
                partial ? Optional.of(new PartialAggregationController(MAX_PARTIAL_MEMORY, UNIQUE_ROWS_RATIO)) : Optional.empty());
    }

    @Benchmark
    public long[] query()
            throws Exception
    {
        queries++;
        return run(false);
    }

    private static final class Totals
            implements Consumer<Page>
    {
        private final boolean check;
        private long groups;
        private long rows;
        private long checksum1;
        private long checksum2;

        private Totals(boolean check)
        {
            this.check = check;
        }

        @Override
        public void accept(Page output)
        {
            groups += output.getPositionCount();
            if (check) {
                for (int i = 0; i < output.getPositionCount(); i++) {
                    long key = BIGINT.getLong(output.getBlock(0), i);
                    long count = BIGINT.getLong(output.getBlock(1), i);
                    rows += count;
                    checksum1 += key * count;
                    checksum2 += key ^ BIGINT.getLong(output.getBlock(2), i);
                }
            }
        }
    }

    private long[] runGpu(boolean check)
            throws Exception
    {
        List<Totals> totals = new ArrayList<>();
        for (int d = 0; d < drivers; d++) {
            totals.add(new Totals(check));
        }
        GpuGroupBy.run(pages, ImmutableList.of(Output.KEY, Output.COUNT_ROWS, Output.SUM), workers, totals);
        long[] result = new long[5];
        for (Totals t : totals) {
            result[0] += t.groups;
            result[1] += t.rows;
            result[2] += t.checksum1;
            result[3] += t.checksum2;
        }
        return result;
    }

    /** Input pages or a table scan's worth of them -> [partial aggregation] -> exchange */
    private static final class Producer
    {
        private final List<Page> input;
        private final AtomicInteger next;   // shared, like splits
        private final Operator partial;     // null: raw rows
        private final LocalExchangeSink sink;
        private boolean noMoreInput;
        private boolean done;
        private long rowsOut;

        private Producer(List<Page> input, AtomicInteger next, Operator partial, LocalExchangeSink sink)
        {
            this.input = input;
            this.next = next;
            this.partial = partial;
            this.sink = sink;
        }

        private Page nextPage()
        {
            int i = next.getAndIncrement();
            return i < input.size() ? input.get(i) : null;
        }

        /** Handles one page; false if there was nothing to do */
        private boolean step()
        {
            if (done || !sink.waitForWriting().isDone()) {
                return false;
            }
            if (partial == null) {
                Page page = nextPage();
                if (page == null) {
                    sink.finish();
                    done = true;
                }
                else {
                    rowsOut += page.getPositionCount();
                    sink.addPage(page);
                }
                return true;
            }
            if (!noMoreInput && partial.needsInput()) {
                Page page = nextPage();
                if (page == null) {
                    noMoreInput = true;
                    partial.finish();
                }
                else {
                    addInput(partial, page);
                }
            }
            Page output = getOutput(partial);
            if (output != null) {
                rowsOut += output.getPositionCount();
                sink.addPage(output);
            }
            if (partial.isFinished()) {
                sink.finish();
                done = true;
            }
            return true;
        }
    }

    private static void addInput(Operator operator, Page page)
    {
        try {
            operator.addInput(page);
        }
        catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    private static Page getOutput(Operator operator)
    {
        try {
            return operator.getOutput();
        }
        catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /** Exchange or pages that are already split -> final aggregation -> result */
    private static final class ResultReader
    {
        private final LocalExchangeSource source;   // null: use pages
        private final List<Page> pages;
        private final Operator aggregation;
        private int next;
        private boolean finishing;
        private boolean done;
        private final Totals totals;

        private ResultReader(LocalExchangeSource source, List<Page> pages, Operator aggregation, boolean check)
        {
            this.source = source;
            this.pages = pages;
            this.aggregation = aggregation;
            this.totals = new Totals(check);
        }

        private boolean step()
        {
            if (done) {
                return false;
            }
            if (!finishing) {
                if (!aggregation.needsInput()) {   // waiting for memory
                    getOutput(aggregation);
                    return false;
                }
                Page page = source != null ? source.removePage() : next < pages.size() ? pages.get(next++) : null;
                if (page != null) {
                    addInput(aggregation, page);
                    return true;
                }
                if (source != null && !source.isFinished()) {
                    return false;
                }
                aggregation.finish();
                finishing = true;
            }
            Page output = getOutput(aggregation);
            if (output != null) {
                totals.accept(output);
            }
            done = aggregation.isFinished();
            return true;
        }
    }

    private long[] run(boolean check)
            throws Exception
    {
        if (mode.equals("gpu")) {
            return runGpu(check);
        }
        TaskContext task = TestingTaskContext.builder(notifications, scheduled, SESSION)
                .setQueryMaxMemory(DataSize.of(100, GIGABYTE))
                .setMemoryPoolSize(DataSize.of(100, GIGABYTE))
                .build();
        PipelineContext pipeline1 = task.addPipelineContext(0, true, false, false);
        PipelineContext pipeline2 = task.addPipelineContext(1, false, true, false);
        boolean partial = mode.equals("partial");
        boolean presplit = mode.equals("presplit");

        HashAggregationOperatorFactory partialFactory = aggregation(0, Step.PARTIAL, ImmutableList.of(
                count.createAggregatorFactory(Step.PARTIAL, ImmutableList.of(), OptionalInt.empty()),
                sum.createAggregatorFactory(Step.PARTIAL, ImmutableList.of(1), OptionalInt.empty())));
        HashAggregationOperatorFactory finalFactory = partial
                ? aggregation(1, Step.FINAL, ImmutableList.of(
                        count.createAggregatorFactory(Step.FINAL, ImmutableList.of(1), OptionalInt.empty()),
                        sum.createAggregatorFactory(Step.FINAL, ImmutableList.of(2), OptionalInt.empty())))
                : aggregation(1, Step.SINGLE, ImmutableList.of(
                        count.createAggregatorFactory(Step.SINGLE, ImmutableList.of(), OptionalInt.empty()),
                        sum.createAggregatorFactory(Step.SINGLE, ImmutableList.of(1), OptionalInt.empty())));

        List<Producer> producers = new ArrayList<>();
        List<ResultReader> consumers = new ArrayList<>();
        if (presplit) {
            for (int d = 0; d < drivers; d++) {
                consumers.add(new ResultReader(null, splitPages.get(d), finalFactory.createOperator(pipeline2.addDriverContext()), check));
            }
        }
        else {
            LocalExchange exchange = new LocalExchange(null, SESSION, drivers, FIXED_HASH_DISTRIBUTION, OptionalInt.empty(),
                    ImmutableList.of(0), ImmutableList.of(BIGINT), EXCHANGE_BUFFER, newSimpleAggregatedMemoryContext(),
                    HASH_COMPILER, DataSize.of(32, MEGABYTE), () -> 0L);
            LocalExchangeSinkFactory sinks = exchange.createSinkFactory();
            sinks.noMoreSinkFactories();
            AtomicInteger nextPage = new AtomicInteger();
            for (int d = 0; d < drivers; d++) {
                DriverContext driver = pipeline1.addDriverContext();
                producers.add(new Producer(pages, nextPage, partial ? partialFactory.createOperator(driver) : null, sinks.createSink()));
                consumers.add(new ResultReader(exchange.getNextSource(), null, finalFactory.createOperator(pipeline2.addDriverContext()), check));
            }
            sinks.close();
        }

        List<Future<?>> running = new ArrayList<>();
        for (int d = 0; d < drivers; d++) {
            ResultReader consumer = consumers.get(d);
            Producer producer = presplit ? null : producers.get(d);
            if (threadPerDriver && producer != null) {
                running.add(workers.submit(() -> {
                    while (!producer.done) {
                        if (!producer.step()) {
                            producer.sink.waitForWriting().get();
                        }
                    }
                    return null;
                }));
                running.add(workers.submit(() -> {
                    while (!consumer.done) {
                        if (!consumer.step() && !consumer.done) {
                            consumer.source.waitForReading().get();
                        }
                    }
                    return null;
                }));
            }
            else {
                running.add(workers.submit(() -> {
                    while (!consumer.done || (producer != null && !producer.done)) {
                        boolean progress = false;
                        while (consumer.step()) {   // empty the exchange first, so that it does not fill up
                            progress = true;
                        }
                        if (producer != null) {
                            progress |= producer.step();
                        }
                        if (!progress) {
                            Thread.onSpinWait();
                        }
                    }
                    return null;
                }));
            }
        }
        for (Future<?> future : running) {
            future.get();
        }

        long[] result = new long[5];
        for (ResultReader c : consumers) {
            result[0] += c.totals.groups;
            result[1] += c.totals.rows;
            result[2] += c.totals.checksum1;
            result[3] += c.totals.checksum2;
            c.aggregation.close();
        }
        for (Producer p : producers) {
            result[4] += p.rowsOut;
            if (p.partial != null) {
                p.partial.close();
            }
        }
        return result;
    }
}
