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
import io.trino.spi.TrinoException;
import io.trino.spi.block.Block;
import io.trino.spi.block.DictionaryBlock;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.RunLengthEncodedBlock;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Random;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.Consumer;
import java.util.function.LongSupplier;
import java.util.stream.LongStream;

import static io.trino.spi.StandardErrorCode.NUMERIC_VALUE_OUT_OF_RANGE;
import static io.trino.spi.type.BigintType.BIGINT;

/** Compares GpuAggregation with a HashMap. Run with -Dgpu.chunk-rows=100000 -Dgpu.buffer-rows=1000000 to reach more paths with less data */
public final class GpuGroupByTest
{
    private record Agg(long rows, long values, Object sum) {}

    private static final ExecutorService EXECUTOR = Executors.newCachedThreadPool(Thread.ofPlatform().daemon().factory());
    private static final Object NULL_KEY = "null";

    private GpuGroupByTest() {}

    private static Block nullable(Long... values)
    {
        long[] valid = new long[(values.length + 63) / 64];
        long[] raw = new long[values.length];
        for (int i = 0; i < values.length; i++) {
            if (values[i] != null) {
                raw[i] = values[i];
                valid[i >> 6] |= 1L << i;
            }
            else {
                raw[i] = 0xDEAD;   // must be ignored
            }
        }
        return new LongArrayBlock(values.length, Optional.of(valid), raw);
    }

    private static Block longs(long... values)
    {
        return new LongArrayBlock(values.length, Optional.empty(), values);
    }

    private static Long get(Block block, int position)
    {
        return block.isNull(position) ? null : BIGINT.getLong(block, position);
    }

    private static Map<Object, Agg> gpu(List<Page> pages, int threads)
            throws Exception
    {
        Map<Object, Agg> result = new ConcurrentHashMap<>();
        Consumer<Page> output = page -> {
            for (int i = 0; i < page.getPositionCount(); i++) {
                Long key = get(page.getBlock(0), i);
                Long sum = get(page.getBlock(2), i);
                Agg agg = new Agg(get(page.getBlock(1), i), get(page.getBlock(3), i), sum == null ? NULL_KEY : BigInteger.valueOf(sum));
                if (result.put(key == null ? NULL_KEY : key, agg) != null) {
                    throw new IllegalStateException("duplicate group");
                }
            }
        };
        List<Consumer<Page>> outputs = new ArrayList<>();
        for (int i = 0; i < threads; i++) {
            outputs.add(output);
        }
        GpuGroupBy.run(pages, GpuGroupBy.ALL_OUTPUTS, EXECUTOR, outputs);
        return result;
    }

    /** The rows of `nodes` nodes: a partial step for each, then one that merges their results */
    private static Map<Object, List<Object>> twoSteps(List<List<Page>> nodes, List<Output> outputs, int threads)
            throws Exception
    {
        List<Page> partials = new ArrayList<>();
        for (List<Page> node : nodes) {
            partials.addAll(GpuGroupBy.runStep(Step.PARTIAL, GpuGroupBy.RAW, node, outputs, 0.8, EXECUTOR, threads));
        }
        Input channels = new Input(0, channel(outputs, Output.COUNT_ROWS), channel(outputs, Output.COUNT_VALUES), channel(outputs, Output.SUM));
        Map<Object, List<Object>> result = new HashMap<>();
        for (Page page : GpuGroupBy.runStep(Step.FINAL, channels, partials, outputs, 1, EXECUTOR, threads)) {
            for (int i = 0; i < page.getPositionCount(); i++) {
                List<Object> row = new ArrayList<>();
                for (int channel = 1; channel < outputs.size(); channel++) {
                    Long value = get(page.getBlock(channel), i);
                    row.add(value == null ? NULL_KEY : value);
                }
                Long key = get(page.getBlock(0), i);
                if (result.put(key == null ? NULL_KEY : key, row) != null) {
                    throw new IllegalStateException("duplicate group");
                }
            }
        }
        return result;
    }

    private static OptionalInt channel(List<Output> outputs, Output output)
    {
        return outputs.contains(output) ? OptionalInt.of(outputs.indexOf(output)) : OptionalInt.empty();
    }

    private static boolean overflows(Map<Object, Agg> groups)
    {
        return groups.values().stream().anyMatch(agg -> agg.sum instanceof BigInteger sum && sum.bitLength() > 63);
    }

    // Sums need the counts of values or null sums, and counts can be missing: try all kinds of partial results
    private static final List<List<Output>> PARTIAL_OUTPUTS = List.of(
            GpuGroupBy.ALL_OUTPUTS,
            List.of(Output.KEY, Output.SUM),
            List.of(Output.KEY, Output.COUNT_ROWS, Output.SUM),
            List.of(Output.KEY, Output.COUNT_VALUES),
            List.of(Output.KEY, Output.SUM, Output.COUNT_VALUES));

    private static void checkTwoSteps(String name, List<Page> pages, int threads, Map<Object, Agg> expected)
            throws Exception
    {
        List<List<Page>> nodes = List.of(new ArrayList<>(), new ArrayList<>(), new ArrayList<>());
        for (int i = 0; i < pages.size(); i++) {
            nodes.get(i % 3).add(pages.get(i));
        }
        // like in Trino, the partial sum of a node must fit too
        boolean overflow = overflows(expected);
        for (List<Page> node : nodes) {
            overflow |= overflows(expected(node));
        }
        for (List<Output> outputs : expected.size() > 100_000 ? PARTIAL_OUTPUTS.subList(0, 2) : PARTIAL_OUTPUTS) {
            boolean fails = overflow && outputs.contains(Output.SUM);
            boolean ok;
            try {
                Map<Object, List<Object>> actual = twoSteps(nodes, outputs, threads);
                ok = !fails && actual.size() == expected.size();
                for (var group : actual.entrySet()) {
                    Agg agg = expected.get(group.getKey());
                    for (int i = 1; ok && i < outputs.size(); i++) {
                        Object value = switch (outputs.get(i)) {
                            case COUNT_ROWS -> agg.rows;
                            case COUNT_VALUES -> agg.values;
                            default -> agg.sum instanceof BigInteger sum ? (Object) sum.longValueExact() : agg.sum;
                        };
                        ok = value.equals(group.getValue().get(i - 1));
                    }
                }
            }
            catch (ExecutionException e) {
                ok = fails && e.getCause() instanceof TrinoException t && t.getErrorCode().equals(NUMERIC_VALUE_OUT_OF_RANGE.toErrorCode());
                if (!ok) {
                    e.printStackTrace();
                }
            }
            if (!ok) {
                System.err.println("FAIL two steps, " + outputs + ": " + name);
                System.exit(1);
            }
        }
        System.err.println("PASS two steps: " + name + (overflow ? " (overflow reported)" : ""));
    }

    private static Map<Object, Agg> expected(List<Page> pages)
    {
        Map<Object, Agg> expected = new HashMap<>();
        for (Page page : pages) {
            for (int i = 0; i < page.getPositionCount(); i++) {
                Long key = get(page.getBlock(0), i);
                Long value = get(page.getBlock(1), i);
                expected.merge(
                        key == null ? NULL_KEY : key,
                        value == null ? new Agg(1, 0, NULL_KEY) : new Agg(1, 1, BigInteger.valueOf(value)),
                        (a, b) -> new Agg(a.rows + b.rows, a.values + b.values, a.values == 0 ? b.sum : b.values == 0 ? a.sum : ((BigInteger) a.sum).add((BigInteger) b.sum)));
            }
        }
        return expected;
    }

    private static void check(String name, List<Page> pages, int threads)
            throws Exception
    {
        Map<Object, Agg> expected = expected(pages);
        boolean overflow = expected.values().stream().anyMatch(agg -> agg.sum instanceof BigInteger sum && sum.bitLength() > 63);
        if (overflow != (name.contains("+ 1") || name.contains("- 1") || name.contains("wraps") || name.startsWith("overflow of") || name.startsWith("overflow only"))) {
            throw new IllegalArgumentException("test data does not match its name: " + name);
        }
        boolean ok;
        try {
            ok = gpu(pages, threads).equals(expected) && !overflow;
        }
        catch (ExecutionException e) {
            ok = overflow && e.getCause() instanceof TrinoException t && t.getErrorCode().equals(NUMERIC_VALUE_OUT_OF_RANGE.toErrorCode());
            if (!ok) {
                e.printStackTrace();
            }
        }
        System.err.println((ok ? "PASS " : "FAIL ") + name + " (" + expected.size() + " groups" + (overflow ? ", overflow reported" : "") + ")");
        if (!ok) {
            System.exit(1);
        }
        checkTwoSteps(name, pages, threads, expected);
    }

    private static List<Page> pages(int rows, int maxPage, long keys, double nullKeys, double nullValues, LongSupplier value, Random random)
    {
        List<Page> pages = new ArrayList<>();
        while (rows > 0) {
            int n = Math.min(rows, 1 + random.nextInt(maxPage));
            Long[] k = new Long[n];
            Long[] v = new Long[n];
            for (int i = 0; i < n; i++) {
                k[i] = random.nextDouble() < nullKeys ? null : random.nextLong(-keys, keys);   // includes -1
                v[i] = random.nextDouble() < nullValues ? null : value.getAsLong();
            }
            pages.add(new Page(nullable(k), nullable(v)));
            rows -= n;
        }
        return pages;
    }

    private static List<Page> concat(List<Page> a, List<Page> b)
    {
        List<Page> all = new ArrayList<>(a);
        all.addAll(b);
        return all;
    }

    public static void main(String[] args)
            throws Exception
    {
        Random random = new Random(1);
        boolean failed = false;
        long max = Long.MAX_VALUE;
        long min = Long.MIN_VALUE;
        LongSupplier small = () -> random.nextLong() >> 24;
        LongSupplier big = () -> random.nextLong() >> 6;     // up to 2^57: needs exact sums, fits for few rows per key

        check("no rows", List.of(), 8);
        check("one row", List.of(new Page(longs(5L), longs(7L))), 8);
        check("only key -1", List.of(new Page(longs(-1L, -1), longs(3L, -4))), 1);
        check("only null key", List.of(new Page(nullable((Long) null, null), nullable(3L, null))), 1);
        check("only null values", List.of(new Page(longs(1L, 1, -1), nullable((Long) null, null, null))), 1);
        check("nulls, -1 and extreme keys", List.of(new Page(nullable(-1L, 0L, null, min, max, -2L, -1L, 0L, null), nullable(1L, null, 4L, min, max, 0L, null, null, null))), 2);
        check("few keys", pages(1_000_000, 20_000, 50, 0, 0, small, random), 8);
        check("few keys, nulls", pages(1_000_000, 20_000, 50, .1, .1, small, random), 8);
        check("pages larger than a chunk, nulls", pages(1_000_000, 350_000, 10_000, .01, .5, small, random), 3);
        check("many keys, no nulls", pages(3_000_000, 9_000, 1_500_000, 0, 0, small, random), 8);
        check("many keys, nulls", pages(3_000_000, 9_000, 1_500_000, .01, .3, small, random), 8);
        check("nulls only at the end", concat(pages(2_000_000, 9_000, 1_000_000, 0, 0, small, random), pages(300_000, 9_000, 1_500_000, 0, .5, small, random)), 1);
        check("big values, sums fit", pages(1_500_000, 9_000, 1_000_000, 0, 0, big, random), 8);
        check("big values, nulls, sums fit", pages(1_500_000, 9_000, 1_000_000, 0, .1, big, random), 8);
        check("big values only at the end", concat(pages(1_000_000, 9_000, 500_000, 0, 0, small, random), pages(300_000, 9_000, 500_000, 0, 0, big, random)), 1);

        check("sum is exactly the maximum", List.of(new Page(longs(1L, 1, 2, 2), longs(max - 5, 5, min + 5, -5))), 1);
        check("sum is the maximum + 1", List.of(new Page(longs(1L, 1, 2), longs(max, 1, 0))), 1);
        check("sum is the minimum - 1", List.of(new Page(longs(1L, 1, 2), longs(min, -1, 0))), 1);
        check("sum wraps around to 0", List.of(new Page(longs(1L, 1, 2), longs(min, min, 0))), 1);
        check("overflow of key -1", List.of(new Page(longs(-1L, -1, 2), longs(max, 1, 0))), 1);
        check("overflow of the null key", List.of(new Page(nullable((Long) null, null), longs(max, 1L))), 1);
        check("partial sums overflow, the total fits", List.of(new Page(longs(1L, 1, 1, -1, -1, -1), longs(max, max, -max, -max, -max, max))), 1);
        check("null key: partial sums overflow, the total fits", List.of(new Page(nullable((Long) null, null, null), longs(max, max, -max))), 1);
        List<Page> cancelling = new ArrayList<>();
        for (long sign : new long[] {1, 1, -1, -1}) {   // the sum of each key is small, but not on the way there
            for (long from = -200_000; from < 200_000; from += 8_000) {
                cancelling.add(new Page(longs(LongStream.range(from, from + 8_000).toArray()), longs(LongStream.range(from, from + 8_000).map(k -> sign * (max - Math.abs(k * 7919) - (sign > 0 ? k & 1 : 0))).toArray())));
            }
        }
        check("large values that cancel out, sums fit", cancelling, 8);

        int[] ids = random.ints(5_000, 0, 5).toArray();
        check("dictionary, run-length and sliced blocks", List.of(
                new Page(DictionaryBlock.create(ids.length, nullable(-1L, 10L, 20L, 30L, null), ids), RunLengthEncodedBlock.create(longs(2L), ids.length)),
                new Page(DictionaryBlock.create(ids.length, longs(-1L, 10L, 20L, 30L, 40L), ids), DictionaryBlock.create(ids.length, nullable(1L, null, 3L, 4L, 5L), ids)),
                new Page(RunLengthEncodedBlock.create(nullable((Long) null), 10), RunLengthEncodedBlock.create(nullable((Long) null), 10)),
                new Page(nullable(1L, 2L, null, 4L, 5L), nullable(6L, null, 8L, 9L, 10L)).getRegion(1, 3)), 4);

        // one page per node
        check("overflow only when merging nodes", List.of(new Page(longs(1L), longs(max)), new Page(longs(1L), longs(1L))), 1);
        check("merging: partial sums overflow, the total fits", List.of(new Page(longs(1L, -1), longs(max, max)), new Page(longs(1L, -1), longs(max, max)), new Page(longs(1L, -1), longs(-max, -max))), 1);
        check("merging: nulls on some nodes", List.of(new Page(nullable(1L, 2L, -1L, null), nullable(null, null, null, null)), new Page(nullable(1L, -1L, null), nullable(5L, 6L, 7L))), 1);
        long passed = GpuAggregation.passedRows();
        check("few duplicates, no early stop", pages(3_000_000, 9_000, 1_000_000, 0, .1, small, random), 8);
        if (GpuAggregation.passedRows() != passed) {
            System.err.println("FAIL partial aggregation stopped although it is useful");
            System.exit(1);
        }
        check("almost unique keys", pages(9_000_000, 9_000, 1L << 40, .001, .1, small, random), 8);
        long rows = GpuAggregation.passedRows() - passed;
        System.err.println((rows > 0 ? "PASS " : "FAIL ") + rows + " almost unique rows passed on without aggregating them");
        if (rows == 0) {
            System.exit(1);
        }

        // An aggregation outputs its groups ordered by their hash, which must not matter for the next one
        List<Page> groups = GpuGroupBy.runStep(Step.PARTIAL, GpuGroupBy.RAW, pages(4_000_000, 9_000, 1L << 40, 0, 0, small, random), GpuGroupBy.ALL_OUTPUTS, 1, EXECUTOR, 1);
        long groupCount = groups.stream().mapToLong(Page::getPositionCount).sum();
        for (Step step : new Step[] {Step.FINAL, Step.SINGLE}) {
            Input channels = step == Step.FINAL ? new Input(0, OptionalInt.of(1), OptionalInt.of(3), OptionalInt.of(2)) : new Input(0, OptionalInt.empty(), OptionalInt.empty(), OptionalInt.of(2));
            boolean ok;
            try {
                ok = groupCount == GpuGroupBy.runStep(step, channels, groups, GpuGroupBy.ALL_OUTPUTS, 1, EXECUTOR, 1).stream().mapToLong(Page::getPositionCount).sum();
            }
            catch (ExecutionException e) {
                System.err.println(e.getCause().getMessage());
                ok = false;
            }
            System.err.println((ok ? "PASS " : "FAIL ") + step + " aggregation of the output of another (" + groupCount + " groups)");
            failed |= !ok;
        }
        if (failed) {
            System.exit(1);
        }

        List<List<Page>> inputs = new ArrayList<>();
        for (int i = 0; i < 6; i++) {
            inputs.add(pages(800_000, 9_000, i % 2 == 0 ? 100 : 700_000, i == 5 ? 0 : .01 * i, .1 * (i / 2), i == 5 ? big : small, random));
        }
        List<Future<Boolean>> queries = new ArrayList<>();
        for (int round = 0; round < 3; round++) {
            for (List<Page> input : inputs) {
                queries.add(EXECUTOR.submit(() -> gpu(input, 4).equals(expected(input))));
            }
        }
        for (Future<Boolean> query : queries) {
            if (!query.get()) {
                System.err.println("FAIL concurrent aggregations");
                System.exit(1);
            }
        }
        System.err.println("PASS 18 concurrent aggregations with 4 threads each");
        long unexpected = io.trino.operator.gpu.GpuAggregation.unexpectedMemory();
        System.err.println((unexpected <= 0 ? "PASS" : "FAIL") + " steps use at most the memory they announce: " + unexpected + " bytes more");
        if (unexpected > 0) {
            System.exit(1);
        }
        System.err.println("ALL PASSED");
    }
}
