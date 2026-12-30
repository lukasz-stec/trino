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
import io.trino.metadata.TestingFunctionResolution;
import io.trino.operator.AggregationMetrics;
import io.trino.operator.FlatGroupByHash;
import io.trino.operator.FlatHashStrategyCompiler;
import io.trino.operator.GroupByHash;
import io.trino.operator.NullSafeHashCompiler;
import io.trino.operator.Work;
import io.trino.operator.aggregation.AggregatorFactory;
import io.trino.operator.aggregation.GroupedAggregator;
import io.trino.spi.Page;
import io.trino.spi.block.Block;
import io.trino.spi.block.BlockBuilder;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.type.TypeOperators;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.ThreadParams;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.TimeUnit;

import static io.trino.operator.UpdateMemory.NOOP;
import static io.trino.spi.type.BigintType.BIGINT;
import static io.trino.sql.analyzer.TypeDescriptorProvider.fromTypes;
import static io.trino.sql.planner.plan.AggregationNode.Step.SINGLE;

/**
 * Trino's io.trino.operator.BenchmarkGroupByHash, limited to one BIGINT key, with the data of
 * groupby_incremental.cu and with the count(*) and sum(value) accumulators.
 * <p>
 * With several threads each one owns a hash table and an equal, disjoint share of the rows and keys,
 * like the drivers of a hash-partitioned aggregation. The cost of partitioning is not included.
 */
@State(Scope.Thread)
@OutputTimeUnit(TimeUnit.NANOSECONDS)
@BenchmarkMode(Mode.AverageTime)
@Fork(value = 1, jvmArgs = {"-Xms12g", "-Xmx12g", "--add-modules=jdk.incubator.vector"})
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
public class GroupByBench
{
    private static final int EXPECTED_SIZE = 10_000;   // as in BenchmarkGroupByHash and Trino's default
    private static final TypeOperators TYPE_OPERATORS = new TypeOperators();
    private static final FlatHashStrategyCompiler FLAT_COMPILER = new FlatHashStrategyCompiler(TYPE_OPERATORS, new NullSafeHashCompiler(TYPE_OPERATORS));

    // Totals over all threads. JMH's score is per call: ns per row = score / rows (run_jmh.sh does this)
    @Param("10000000")
    public long rows;
    @Param("3000000")
    public long groups;
    @Param("8192")
    public int pageRows;
    // BIGINT: what Trino uses for a single bigint key; FLAT: any other key, and BenchmarkGroupByHash
    @Param({"BIGINT", "FLAT"})
    public String hash;

    private final List<Page> pages = new ArrayList<>();
    private AggregatorFactory countFactory;
    private AggregatorFactory sumFactory;

    private static long fmix64(long k)
    {
        k ^= k >>> 33;
        k *= 0xff51afd7ed558ccdL;
        k ^= k >>> 33;
        k *= 0xc4ceb9fe1a85ec53L;
        k ^= k >>> 33;
        return k;
    }

    @Setup
    public void setup(ThreadParams thread)
    {
        long threads = thread.getThreadCount();
        long t = thread.getThreadIndex();
        long firstKey = groups * t / threads;
        long keyCount = groups * (t + 1) / threads - firstKey;
        long end = rows * (t + 1) / threads;
        for (long from = rows * t / threads; from < end; from += pageRows) {
            int n = (int) Math.min(pageRows, end - from);
            long[] keys = new long[n];
            long[] values = new long[n];
            for (int j = 0; j < n; j++) {
                long i = from + j;   // genData() in groupby_common.cuh, bit for bit
                double u = (fmix64(i + 0x9E3779B97F4A7C15L) >>> 11) * 0x1.0p-53;
                long idx = firstKey + Math.min((long) (u * (double) keyCount), keyCount - 1);
                keys[j] = fmix64(idx + 0x5851F42D4C957F2DL) & Long.MAX_VALUE;
                values[j] = Long.remainderUnsigned(fmix64(i ^ 0xD1B54A32D192ED03L), 1000);
            }
            pages.add(new Page(new LongArrayBlock(n, Optional.empty(), keys), new LongArrayBlock(n, Optional.empty(), values)));
        }

        TestingFunctionResolution functions = new TestingFunctionResolution();
        countFactory = functions.getAggregateFunction("count", ImmutableList.of()).createAggregatorFactory(SINGLE, ImmutableList.of(), OptionalInt.empty());
        sumFactory = functions.getAggregateFunction("sum", fromTypes(BIGINT)).createAggregatorFactory(SINGLE, ImmutableList.of(1), OptionalInt.empty());

        if (threads == 1) {
            check();
        }
    }

    private GroupByHash createHash()
    {
        return switch (hash) {
            // BigintGroupByHash in Trino 484, LongGroupByHash later
            case "BIGINT" -> GroupByHash.createGroupByHash(ImmutableList.of(BIGINT), false, EXPECTED_SIZE, false, FLAT_COMPILER, NOOP);
            case "FLAT" -> new FlatGroupByHash(ImmutableList.of(BIGINT), false, EXPECTED_SIZE, false, FLAT_COMPILER, NOOP);
            default -> throw new IllegalArgumentException(hash);
        };
    }

    private static <T> T finish(Work<T> work, boolean result)
    {
        while (!work.process()) {}
        return result ? work.getResult() : null;
    }

    /** The hash table alone, the same as BenchmarkGroupByHash.addPages */
    @Benchmark
    public Object addPages()
    {
        GroupByHash groupByHash = createHash();
        for (Page page : pages) {
            finish(groupByHash.addPage(page.getColumns(0)), false);
        }
        return groupByHash;
    }

    private record State3(GroupByHash hash, GroupedAggregator count, GroupedAggregator sum) {}

    /** count(*), sum(value) GROUP BY key, the way InMemoryHashAggregationBuilder.processPage does it */
    @Benchmark
    public Object aggregate()
    {
        GroupByHash groupByHash = createHash();
        GroupedAggregator count = countFactory.createGroupedAggregator(new AggregationMetrics());
        GroupedAggregator sum = sumFactory.createGroupedAggregator(new AggregationMetrics());
        for (Page page : pages) {
            int[] groupIds = finish(groupByHash.getGroupIds(page.getColumns(0)), true);
            count.processPage(groupByHash.getGroupCount(), groupIds, page);
            sum.processPage(groupByHash.getGroupCount(), groupIds, page);
        }
        return new State3(groupByHash, count, sum);
    }

    /** Prints the checksums that groupby_incremental prints for the same rows and keys */
    private void check()
    {
        State3 state = (State3) aggregate();
        int groupCount = state.hash().getGroupCount();
        long cs1 = 0;
        long cs2 = 0;
        long total = 0;
        int step = 1 << 20;
        for (int from = 0; from < groupCount; from += step) {
            int n = Math.min(step, groupCount - from);
            io.trino.spi.PageBuilder keys = new io.trino.spi.PageBuilder(n, ImmutableList.of(BIGINT));
            BlockBuilder counts = BIGINT.createFixedSizeBlockBuilder(n);
            BlockBuilder sums = BIGINT.createFixedSizeBlockBuilder(n);
            for (int g = from; g < from + n; g++) {
                keys.declarePosition();
                state.hash().appendValuesTo(g, keys);
                state.count().evaluate(g, counts);
                state.sum().evaluate(g, sums);
            }
            Block k = keys.build().getBlock(0);
            Block c = counts.build();
            Block s = sums.build();
            for (int i = 0; i < n; i++) {
                cs1 += BIGINT.getLong(k, i) * BIGINT.getLong(c, i);
                cs2 += BIGINT.getLong(k, i) ^ BIGINT.getLong(s, i);
                total += BIGINT.getLong(c, i);
            }
        }
        if (total != rows) {
            throw new IllegalStateException("counted " + total + " rows of " + rows);
        }
        System.out.println("CHECK rows=%d keys=%d %s groups=%d checksums %016x %016x".formatted(rows, groups, hash, groupCount, cs1, cs2));
    }
}
