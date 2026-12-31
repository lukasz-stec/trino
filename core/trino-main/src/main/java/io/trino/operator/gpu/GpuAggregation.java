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
package io.trino.operator.gpu;

import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.errorprone.annotations.ThreadSafe;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import io.trino.operator.gpu.GpuLibrary.Chunk;
import io.trino.operator.gpu.GpuLibrary.NativeAggregation;
import io.trino.operator.gpu.GpuLibrary.ResultBuffer;
import io.trino.spi.Page;
import io.trino.spi.TrinoException;
import io.trino.spi.block.Block;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.RunLengthEncodedBlock;

import java.lang.foreign.MemorySegment;
import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.List;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import java.util.function.LongSupplier;
import java.util.stream.LongStream;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;
import static io.trino.operator.gpu.GpuLibrary.CHUNK_ROWS;
import static io.trino.operator.gpu.GpuLibrary.GPU_THREAD;
import static io.trino.operator.gpu.GpuLibrary.RESULT_ROWS;
import static io.trino.spi.StandardErrorCode.GENERIC_INSUFFICIENT_RESOURCES;
import static io.trino.spi.StandardErrorCode.NUMERIC_VALUE_OUT_OF_RANGE;
import static io.trino.spi.type.BigintType.BIGINT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.util.concurrent.TimeUnit.NANOSECONDS;

/**
 * count(*), count(value), sum(value) GROUP BY key on the GPU, shared by all drivers of a task.
 * <p>
 * Any number of sinks add pages at the same time, by copying them into the current chunk. Rows are
 * not partitioned between them: all chunks go to one hash table in GPU memory, which many GPU cores
 * update at once. When the last sink finishes, any number of sources read the result, each a
 * different part of it.
 * <p>
 * With several nodes there are two steps, as in Trino, and with the same columns in between:
 * PARTIAL aggregates the rows of one node, so that only one row per group has to be sent to other
 * nodes, and FINAL merges these partial results. Each step has one hash table per task.
 */
@ThreadSafe
public final class GpuAggregation
{
    /** What an output column contains */
    public enum Output
    {
        KEY, COUNT_ROWS, COUNT_VALUES, SUM
    }

    public enum Step
    {
        SINGLE, PARTIAL, FINAL
    }

    /**
     * Input channels. SINGLE and PARTIAL: key and the value to count and sum. FINAL: the key, and the
     * partial results that exist, count(*), count(value), and sum in value.
     */
    public record Input(int key, OptionalInt countRows, OptionalInt countValues, OptionalInt value) {}

    // One being filled, one being copied, one being aggregated, and one spare
    private static final int MAX_CHUNKS = 4;
    private static final int OUTPUT_PAGE_ROWS = 32 * 1024;

    private static final int MAX_PASSED_PAGES = 64;
    private static final Block ONE = new LongArrayBlock(1, Optional.empty(), new long[] {1});
    private static final AtomicLong PASSED_ROWS = new AtomicLong();

    private static final GpuMemoryGate MEMORY_GATE = new GpuMemoryGate(
            GpuAggregation::availableMemory,
            GpuAggregation::runWithVictims,
            System::nanoTime,
            (task, delay) -> GPU_THREAD.schedule(task, delay.toNanos(), NANOSECONDS),
            Duration.ofSeconds(Integer.getInteger("gpu.memory-patience-seconds", 30)));
    // for tests: compares the memory that steps use with what they were expected to need at most
    private static final boolean CHECK_MEMORY = Boolean.getBoolean("gpu.check-memory");
    private static final AtomicLong UNEXPECTED_MEMORY = new AtomicLong();
    private static final AtomicLong UNKNOWN_QUERIES = new AtomicLong();

    private static final AtomicLong PEAK_MEMORY = new AtomicLong();

    private final Step step;
    private final Input input;
    private final List<Output> outputs;
    private final double maxUniqueRatio;
    private final boolean hasValues;
    private final boolean needsSum;   // if not, values are sent as 0, so that their sum cannot overflow

    // PARTIAL: set when aggregating hardly reduces the rows. Then the remaining ones are passed on
    private volatile boolean passThrough;
    @GuardedBy("this")
    private final Deque<Page> passed = new ArrayDeque<>();
    @GuardedBy("this")
    private SettableFuture<Void> outputAvailable;

    private final GpuMemoryGate.Client memoryClient;

    // Native memory is only released once nobody uses it
    private final ReentrantReadWriteLock memoryLock = new ReentrantReadWriteLock();
    @GuardedBy("memoryLock")
    private boolean closed;

    private volatile Throwable failure;

    @GuardedBy("this")
    private final Deque<ChunkState> free = new ArrayDeque<>();
    @GuardedBy("this")
    private final List<ChunkState> chunks = new ArrayList<>();
    @GuardedBy("this")
    private ChunkState current;
    @GuardedBy("this")
    private int reserved;
    @GuardedBy("this")
    private SettableFuture<Void> spaceAvailable;
    @GuardedBy("this")
    private int openSinks;
    @GuardedBy("this")
    private boolean noMoreSinks;
    @GuardedBy("this")
    private boolean finishing;

    // The group of the null key is not sent to the GPU
    @GuardedBy("this")
    private long nullKeyRows;
    @GuardedBy("this")
    private long nullKeyValues;
    @GuardedBy("this")
    private long nullKeySumLow;
    @GuardedBy("this")
    private long nullKeySumHigh;

    private NativeAggregation aggregation;   // used by the GPU thread, and by sources after resultReady
    private final SettableFuture<Void> resultReady = SettableFuture.create();
    private final AtomicLong nextGroup = new AtomicLong();
    private final AtomicBoolean nullGroupTaken = new AtomicBoolean();

    private static final MemorySegment ONES = MemorySegment.ofArray(LongStream.generate(() -> 1).limit(CHUNK_ROWS).toArray());

    private static final class ChunkState
    {
        private final Chunk chunk = Chunk.take();
        private final AtomicInteger filled = new AtomicInteger();
        private volatile boolean hasNulls;
    }

    public GpuAggregation(Step step, Input input, List<Output> outputs, double maxUniqueRatio)
    {
        this("%016d".formatted(UNKNOWN_QUERIES.getAndIncrement()), step, input, outputs, maxUniqueRatio);
    }

    /** queryId: if GPU memory runs out, queries whose IDs sort first go on first */
    public GpuAggregation(String queryId, Step step, Input input, List<Output> outputs, double maxUniqueRatio)
    {
        this.memoryClient = new GpuMemoryGate.Client(queryId, this, message -> fail(new GpuLibrary.GpuException(message)));
        this.step = step;
        this.input = input;
        this.outputs = List.copyOf(outputs);
        this.maxUniqueRatio = maxUniqueRatio;
        this.hasValues = input.value().isPresent();
        this.needsSum = outputs.contains(Output.SUM);
    }

    /** Rows that partial aggregations have passed on without aggregating them, of all queries */
    public static long passedRows()
    {
        return PASSED_ROWS.get();
    }

    /** The most bytes of GPU memory that all queries have used at one time since the last call, without the chunks */
    public static long peakMemory()
    {
        return Math.max(GpuLibrary.peakMemory(), PEAK_MEMORY.getAndSet(0));
    }

    /** With -Dgpu.check-memory=true: by how many bytes a step has exceeded what it was expected to need, at most */
    public static long unexpectedMemory()
    {
        return UNEXPECTED_MEMORY.get();
    }

    /** Aggregations that wait for GPU memory, of all queries */
    public static int pausedCount()
    {
        return CompletableFuture.supplyAsync(MEMORY_GATE::paused, GPU_THREAD).join();
    }

    /** Aggregations in GPU memory, of all queries */
    public static int openCount()
    {
        return NativeAggregation.OPEN.get();
    }

    public synchronized Sink createSink()
    {
        checkState(!noMoreSinks, "no more sinks");
        openSinks++;
        return new Sink();
    }

    public void noMoreSinks()
    {
        synchronized (this) {
            noMoreSinks = true;
        }
        finishIfDone();
    }

    private void finishIfDone()
    {
        ChunkState last = null;
        int lastRows = 0;
        synchronized (this) {
            if (!noMoreSinks || openSinks > 0 || finishing) {
                return;
            }
            finishing = true;
            if (current != null && reserved > 0) {
                last = current;
                lastRows = reserved;
                current = null;
            }
        }
        if (last != null) {
            submit(last, lastRows);
        }
        onGpu(() -> aggregation == null ? 0 : aggregation.memoryToFinish(), () -> {
            if (aggregation != null && !aggregation.finish()) {
                throw sumOverflow();
            }
            synchronized (this) {
                if (nullKeySumHigh != nullKeySumLow >> 63) {
                    throw sumOverflow();
                }
            }
            wakeAll();
        }, null, true);
    }

    private static TrinoException sumOverflow()
    {
        return new TrinoException(NUMERIC_VALUE_OUT_OF_RANGE, "bigint addition overflow: sum does not fit into a bigint");
    }

    /**
     * need: at most this much GPU memory is allocated. The work waits until there is enough, after
     * which the following work of this aggregation runs. otherwise: done instead of waiting, or null.
     */
    private void onGpu(LongSupplier need, Runnable work, Runnable otherwise, boolean last)
    {
        GPU_THREAD.execute(() -> MEMORY_GATE.submit(
                memoryClient,
                () -> failure == null ? need.getAsLong() : 0,
                guarded(CHECK_MEMORY ? checkMemory(need, work) : work),
                otherwise == null ? null : guarded(otherwise),
                last));
    }

    /** Returns the victims that were dropped */
    private static List<GpuMemoryGate.Client> runWithVictims(Runnable work, List<GpuMemoryGate.Client> victims)
    {
        List<GpuMemoryGate.Client> open = victims.stream()
                .filter(client -> ((GpuAggregation) client.owner()).aggregation != null)
                .toList();
        NativeAggregation.runWithVictims(open.stream().map(client -> ((GpuAggregation) client.owner()).aggregation).toList(), work);
        return open.stream()
                .filter(client -> ((GpuAggregation) client.owner()).aggregation.isDropped())
                .toList();
    }

    private static long availableMemory()
    {
        try {
            return GpuLibrary.availableMemory();
        }
        catch (RuntimeException e) {
            return Long.MAX_VALUE;   // then the step itself fails, instead of waiting forever
        }
    }

    private Runnable guarded(Runnable work)
    {
        return () -> {
            memoryLock.readLock().lock();
            try {
                if (!closed && failure == null) {
                    work.run();
                }
            }
            catch (Throwable e) {
                fail(e);
            }
            finally {
                memoryLock.readLock().unlock();
            }
        };
    }

    private static Runnable checkMemory(LongSupplier need, Runnable work)
    {
        return () -> {
            long expected = GpuLibrary.memory().used() + need.getAsLong();
            work.run();
            long peak = GpuLibrary.memory().peak();
            PEAK_MEMORY.accumulateAndGet(peak, Math::max);
            long unexpected = peak - expected;
            UNEXPECTED_MEMORY.accumulateAndGet(unexpected, Math::max);
        };
    }

    private void fail(Throwable e)
    {
        if (e instanceof GpuLibrary.GpuException) {
            e = new TrinoException(GENERIC_INSUFFICIENT_RESOURCES, "GPU aggregation failed (gpu_aggregation_enabled=false avoids the GPU): " + e.getMessage(), e);
        }
        failure = e;
        wakeAll();
    }

    /** Lets blocked operators run, so that they notice the failure or that the aggregation is closed */
    private void wakeAll()
    {
        resultReady.set(null);
        SettableFuture<Void> waiting;
        SettableFuture<Void> waitingForOutput;
        synchronized (this) {
            waiting = spaceAvailable;
            spaceAvailable = null;
            waitingForOutput = outputAvailable;
            outputAvailable = null;
        }
        if (waiting != null) {
            waiting.set(null);
        }
        if (waitingForOutput != null) {
            waitingForOutput.set(null);
        }
    }

    private void throwIfFailed()
    {
        Throwable e = failure;
        if (e instanceof TrinoException trinoException) {
            // a new exception, because several drivers throw it
            throw new TrinoException(trinoException::getErrorCode, trinoException.getMessage(), e);
        }
        if (e != null) {
            throw new RuntimeException("GPU aggregation failed", e);
        }
    }

    /** A full chunk, or the last one: nobody writes to it any more */
    private void submit(ChunkState state, int rows)
    {
        state.chunk.load(rows, hasValues, state.hasNulls, step == Step.FINAL);
        onGpu(() -> NativeAggregation.memoryToAdd(aggregation, state.chunk, rows, state.hasNulls), () -> {
            if (aggregation == null) {
                aggregation = new NativeAggregation(hasValues, step == Step.FINAL);
            }
            aggregation.add(state.chunk, rows, state.hasNulls);
            if (step == Step.PARTIAL && !passThrough && aggregation.isMostlyUnique(maxUniqueRatio)) {
                passThrough = true;
            }
            reuse(state);
        }, step != Step.PARTIAL ? null : () -> {
            // the other nodes aggregate these rows, and all that follow
            passThrough = true;
            pass(state.chunk, rows, state.hasNulls);
            reuse(state);
        }, false);
    }

    private void reuse(ChunkState state)
    {
        SettableFuture<Void> waiting;
        synchronized (this) {
            state.filled.set(0);
            state.hasNulls = false;
            free.add(state);
            waiting = spaceAvailable;
            spaceAvailable = null;
        }
        if (waiting != null) {
            waiting.set(null);
        }
    }

    private synchronized ListenableFuture<Void> waitForSpace()
    {
        if (passThrough && failure == null && passed.size() >= MAX_PASSED_PAGES) {
            if (spaceAvailable == null) {
                spaceAvailable = SettableFuture.create();
            }
            return spaceAvailable;
        }
        if (passThrough || failure != null || (current != null && reserved < CHUNK_ROWS) || !free.isEmpty() || chunks.size() < MAX_CHUNKS) {
            return immediateVoidFuture();
        }
        if (spaceAvailable == null) {
            spaceAvailable = SettableFuture.create();
        }
        return spaceAvailable;
    }

    /** A chunk that is already filled. Does not wait for space, there are only a few of them */
    private void pass(Chunk chunk, int rows, boolean hasNulls)
    {
        for (int from = 0; from < rows; from += OUTPUT_PAGE_ROWS) {
            int count = Math.min(OUTPUT_PAGE_ROWS, rows - from);
            Block values = null;
            if (hasValues) {
                long[] valid = new long[(count + 63) / 64];
                if (hasNulls) {
                    for (int i = 0; i < count; i++) {
                        if (GpuLibrary.isValid(chunk, from + i)) {
                            valid[i >> 6] |= 1L << i;
                        }
                    }
                }
                values = new LongArrayBlock(count, hasNulls ? Optional.of(valid) : Optional.empty(), longs(chunk.values, from, count));
            }
            pass(new LongArrayBlock(count, Optional.empty(), longs(chunk.keys, from, count)), values, 0, Integer.MAX_VALUE);
        }
        if (hasNulls) {
            GpuLibrary.setAllValid(chunk, rows);
        }
    }

    private static long[] longs(MemorySegment source, int from, int count)
    {
        long[] target = new long[count];
        MemorySegment.copy(source, JAVA_LONG, (long) from * Long.BYTES, target, 0, count);
        return target;
    }

    /** Returns whether there was space */
    private boolean pass(Block keys, Block values, int position, int maxPages)
    {
        int rows = keys.getPositionCount() - position;
        Block[] blocks = new Block[outputs.size()];
        for (int channel = 0; channel < blocks.length; channel++) {
            blocks[channel] = switch (outputs.get(channel)) {
                case KEY -> keys.getRegion(position, rows);
                case COUNT_ROWS -> RunLengthEncodedBlock.create(ONE, rows);
                case COUNT_VALUES -> {
                    if (!values.mayHaveNull()) {
                        yield RunLengthEncodedBlock.create(ONE, rows);
                    }
                    long[] counts = new long[rows];
                    for (int i = 0; i < rows; i++) {
                        counts[i] = values.isNull(position + i) ? 0 : 1;
                    }
                    yield new LongArrayBlock(rows, Optional.empty(), counts);
                }
                case SUM -> values.getRegion(position, rows);
            };
        }
        SettableFuture<Void> waiting;
        synchronized (this) {
            if (passed.size() >= maxPages) {
                return false;
            }
            passed.add(new Page(rows, blocks));
            waiting = outputAvailable;
            outputAvailable = null;
        }
        PASSED_ROWS.addAndGet(rows);
        if (waiting != null) {
            waiting.set(null);
        }
        return true;
    }

    private Page pollPassed()
    {
        Page page;
        SettableFuture<Void> waiting;
        synchronized (this) {
            page = passed.poll();
            if (page == null) {
                return null;
            }
            waiting = spaceAvailable;
            spaceAvailable = null;
        }
        if (waiting != null) {
            waiting.set(null);
        }
        return page;
    }

    /** Adds as many rows as there is space for, and returns how many. Keys must not be null. */
    private int add(Block keys, Block values, Block countRows, Block countValues, boolean hasNullValues, int position)
    {
        ChunkState target;
        int offset;
        int rows;
        synchronized (this) {
            if (current == null) {
                if (free.isEmpty()) {
                    if (chunks.size() == MAX_CHUNKS) {
                        return 0;
                    }
                    ChunkState created = new ChunkState();
                    if (step == Step.FINAL) {
                        created.chunk.allocateCounts();
                    }
                    chunks.add(created);
                    free.add(created);
                }
                current = free.remove();
                reserved = 0;
            }
            target = current;
            offset = reserved;
            rows = Math.min(keys.getPositionCount() - position, CHUNK_ROWS - reserved);
            reserved += rows;
            if (reserved == CHUNK_ROWS) {
                current = null;
            }
        }
        copy(keys, position, target.chunk.keys, offset, rows);
        if (step == Step.FINAL) {
            if (copyPartials(target.chunk, offset, values, countRows, countValues, position, rows)) {
                target.hasNulls = true;
            }
        }
        else if (hasNullValues) {
            for (int i = 0; i < rows; i++) {
                boolean isNull = values.isNull(position + i);
                target.chunk.values.setAtIndex(JAVA_LONG, offset + i, isNull || !needsSum ? 0 : BIGINT.getLong(values, position + i));
                if (isNull) {
                    GpuLibrary.setInvalid(target.chunk, offset + i);
                }
            }
            target.hasNulls = true;
        }
        else if (hasValues && !needsSum) {
            target.chunk.values.asSlice((long) offset * Long.BYTES, (long) rows * Long.BYTES).fill((byte) 0);
        }
        else if (hasValues) {
            copy(values, position, target.chunk.values, offset, rows);
        }
        if (target.filled.addAndGet(rows) == CHUNK_ROWS) {
            submit(target, CHUNK_ROWS);
        }
        return rows;
    }

    /**
     * Sums and both counts. count(*) can be anything if it is not needed. count(value) is needed for
     * the sum too, as the sum of no values is null, but if it is missing it only has to be 0 or not.
     * Returns whether the two counts differ.
     */
    private boolean copyPartials(Chunk target, int offset, Block sums, Block countRows, Block countValues, int position, int rows)
    {
        if (countRows == null && countValues == null) {
            target.counts.asSlice((long) offset * Long.BYTES, (long) rows * Long.BYTES).copyFrom(ONES.asSlice(0, (long) rows * Long.BYTES));
        }
        else if (countRows != null) {
            copy(countRows, position, target.counts, offset, rows);
        }
        boolean nullSums = sums != null && sums.mayHaveNull();
        if (sums != null) {
            if (nullSums) {
                for (int i = 0; i < rows; i++) {
                    target.values.setAtIndex(JAVA_LONG, offset + i, sums.isNull(position + i) ? 0 : BIGINT.getLong(sums, position + i));
                }
            }
            else {
                copy(sums, position, target.values, offset, rows);
            }
        }
        boolean differ = false;
        for (int i = 0; i < rows; i++) {
            long valueCount;
            if (countValues != null) {
                valueCount = BIGINT.getLong(countValues, position + i);
                if (countRows == null) {
                    target.counts.setAtIndex(JAVA_LONG, offset + i, Math.max(1, valueCount));
                }
            }
            else {
                valueCount = nullSums && sums.isNull(position + i) ? 0 : target.counts.getAtIndex(JAVA_LONG, offset + i);
            }
            target.valueCounts.setAtIndex(JAVA_LONG, offset + i, valueCount);
            differ |= valueCount != target.counts.getAtIndex(JAVA_LONG, offset + i);
        }
        return differ;
    }

    private static void copy(Block block, int position, MemorySegment target, int offset, int rows)
    {
        if (block instanceof LongArrayBlock longs) {
            MemorySegment.copy(longs.getRawValues(), longs.getRawValuesOffset() + position, target, JAVA_LONG, (long) offset * Long.BYTES, rows);
            return;
        }
        for (int i = 0; i < rows; i++) {   // dictionary, run-length
            target.setAtIndex(JAVA_LONG, offset + i, BIGINT.getLong(block, position + i));
        }
    }

    private void addNullKeys(long rows, long values, long sumLow, long sumHigh)
    {
        synchronized (this) {
            nullKeyRows += rows;
            nullKeyValues += values;
            nullKeySumLow += sumLow;
            nullKeySumHigh += sumHigh + (Long.compareUnsigned(nullKeySumLow, sumLow) < 0 ? 1 : 0);
        }
    }

    /** Input of one driver. Not thread-safe */
    public final class Sink
    {
        private Block keys;
        private Block values;
        private Block countRows;
        private Block countValues;
        private boolean hasNullValues;
        private int position;
        private boolean finished;

        private Sink() {}

        /** Whether all rows of the last page have been taken over */
        public boolean needsInput()
        {
            throwIfFailed();
            if (keys != null) {
                continueCopying();
            }
            return keys == null && !finished;
        }

        /** Done when needsInput() should be called again */
        public ListenableFuture<Void> waitForSpace()
        {
            return keys == null ? immediateVoidFuture() : GpuAggregation.this.waitForSpace();
        }

        public void addPage(Page page)
        {
            checkState(keys == null && !finished, "sink does not need input");
            Block pageKeys = page.getBlock(input.key());
            Block pageValues = block(page, input.value());
            Block pageCountRows = block(page, input.countRows());
            Block pageCountValues = block(page, input.countValues());
            if (pageKeys.hasNull()) {
                int[] positions = new int[pageKeys.getPositionCount()];
                int count = 0;
                long nullRows = 0;
                long nullValues = 0;
                long low = 0;
                long high = 0;
                for (int i = 0; i < positions.length; i++) {
                    if (!pageKeys.isNull(i)) {
                        positions[count++] = i;
                        continue;
                    }
                    nullRows += pageCountRows == null ? 1 : BIGINT.getLong(pageCountRows, i);
                    boolean hasValue = hasValues && !pageValues.isNull(i);
                    nullValues += pageCountValues != null ? BIGINT.getLong(pageCountValues, i) : hasValue ? 1 : 0;
                    if (hasValue && needsSum) {
                        long value = BIGINT.getLong(pageValues, i);
                        low += value;
                        high += (value >> 63) + (Long.compareUnsigned(low, value) < 0 ? 1 : 0);
                    }
                }
                addNullKeys(nullRows, nullValues, low, high);
                pageKeys = pageKeys.copyPositions(positions, 0, count);
                pageValues = pageValues == null ? null : pageValues.copyPositions(positions, 0, count);
                pageCountRows = pageCountRows == null ? null : pageCountRows.copyPositions(positions, 0, count);
                pageCountValues = pageCountValues == null ? null : pageCountValues.copyPositions(positions, 0, count);
            }
            if (pageKeys.getPositionCount() == 0) {
                return;
            }
            keys = pageKeys;
            values = pageValues;
            countRows = pageCountRows;
            countValues = pageCountValues;
            hasNullValues = hasValues && values.hasNull();
            position = 0;
            continueCopying();
        }

        private static Block block(Page page, OptionalInt channel)
        {
            return channel.isPresent() ? page.getBlock(channel.getAsInt()) : null;
        }

        private void continueCopying()
        {
            memoryLock.readLock().lock();
            try {
                while (position < keys.getPositionCount()) {
                    if (passThrough) {
                        if (closed || !pass(keys, values, position, MAX_PASSED_PAGES)) {
                            return;
                        }
                        break;
                    }
                    int rows = closed ? 0 : add(keys, values, countRows, countValues, hasNullValues, position);
                    if (rows == 0) {
                        return;
                    }
                    position += rows;
                }
                keys = null;
                values = null;
                countRows = null;
                countValues = null;
            }
            catch (GpuLibrary.GpuException e) {
                fail(e);
                throwIfFailed();
            }
            finally {
                memoryLock.readLock().unlock();
            }
        }

        /** Can be called repeatedly. Rows of a page that is not taken over yet are lost, as when a query is cancelled */
        public void finish()
        {
            if (finished) {
                return;
            }
            finished = true;
            keys = null;
            values = null;
            synchronized (GpuAggregation.this) {
                openSinks--;
            }
            finishIfDone();
        }
    }

    /** Done when all input has been aggregated, or there was a failure */
    public ListenableFuture<Void> waitForResult()
    {
        return resultReady;
    }

    /** Done when a source may have a page. In a partial aggregation that can be before the result */
    public synchronized ListenableFuture<Void> waitForOutput()
    {
        if (resultReady.isDone() || !passed.isEmpty()) {
            return immediateVoidFuture();
        }
        if (outputAvailable == null) {
            outputAvailable = SettableFuture.create();
        }
        return outputAvailable;
    }

    public Source createSource()
    {
        return new Source();
    }

    /** Reads a part of the result. Not thread-safe */
    public final class Source
    {
        private ResultBuffer buffer;
        private int bufferRows;
        private int position;
        private boolean finished;

        private Source() {}

        public boolean isFinished()
        {
            return finished;
        }

        /** Returns null if the result is not ready or there is no more */
        public Page nextPage()
        {
            if (finished) {
                return null;
            }
            boolean ready = resultReady.isDone();   // before looking at the passed pages: afterwards there are no new ones
            if (ready) {
                throwIfFailed();
            }
            Page passedPage = pollPassed();
            if (passedPage != null || !ready) {
                return passedPage;
            }
            memoryLock.readLock().lock();
            try {
                if (closed) {
                    finish();
                    return null;
                }
                if (position == bufferRows) {
                    long groups = aggregation == null ? 0 : aggregation.groups();
                    long from = nextGroup.getAndAdd(RESULT_ROWS);
                    if (from >= groups) {
                        finish();
                        return nullKeyPage();
                    }
                    if (buffer == null) {
                        buffer = ResultBuffer.take();
                    }
                    bufferRows = (int) Math.min(RESULT_ROWS, groups - from);
                    position = 0;
                    aggregation.read(buffer, from, bufferRows);
                }
                return bufferPage();
            }
            catch (GpuLibrary.GpuException e) {
                fail(e);
                throwIfFailed();
                throw e;
            }
            finally {
                memoryLock.readLock().unlock();
            }
        }

        public void finish()
        {
            finished = true;
            if (buffer != null) {
                buffer.release();
                buffer = null;
            }
        }

        private long[] column(int index, int rows)
        {
            long[] column = new long[rows];
            MemorySegment.copy(buffer.data, JAVA_LONG, ((long) index * bufferRows + position) * Long.BYTES, column, 0, rows);
            return column;
        }

        private Page bufferPage()
        {
            int rows = Math.min(OUTPUT_PAGE_ROWS, bufferRows - position);
            boolean hasValueCounts = aggregation.hasValueCounts();
            long[] valueCounts = hasValueCounts ? column(3, rows) : null;
            Block[] blocks = new Block[outputs.size()];
            for (int channel = 0; channel < blocks.length; channel++) {
                blocks[channel] = switch (outputs.get(channel)) {
                    case KEY -> new LongArrayBlock(rows, Optional.empty(), column(0, rows));
                    case COUNT_ROWS -> new LongArrayBlock(rows, Optional.empty(), column(1, rows));
                    case COUNT_VALUES -> new LongArrayBlock(rows, Optional.empty(), hasValueCounts ? valueCounts : column(1, rows));
                    case SUM -> sums(column(2, rows), valueCounts);
                };
            }
            position += rows;
            return new Page(rows, blocks);
        }

        /** The sum of no values is null */
        private static Block sums(long[] sums, long[] valueCounts)
        {
            if (valueCounts == null) {
                return new LongArrayBlock(sums.length, Optional.empty(), sums);
            }
            long[] valid = new long[(sums.length + 63) / 64];
            boolean hasNull = false;
            for (int i = 0; i < sums.length; i++) {
                if (valueCounts[i] != 0) {
                    valid[i >> 6] |= 1L << i;
                }
                else {
                    hasNull = true;
                }
            }
            return new LongArrayBlock(sums.length, hasNull ? Optional.of(valid) : Optional.empty(), sums);
        }

        private Page nullKeyPage()
        {
            synchronized (GpuAggregation.this) {
                if (nullKeyRows == 0 || !nullGroupTaken.compareAndSet(false, true)) {
                    return null;
                }
                Block[] blocks = new Block[outputs.size()];
                for (int channel = 0; channel < blocks.length; channel++) {
                    blocks[channel] = switch (outputs.get(channel)) {
                        case KEY -> longOrNull(true, 0);
                        case COUNT_ROWS -> longOrNull(false, nullKeyRows);
                        case COUNT_VALUES -> longOrNull(false, nullKeyValues);
                        case SUM -> longOrNull(nullKeyValues == 0, nullKeySumLow);
                    };
                }
                return new Page(1, blocks);
            }
        }

        private static Block longOrNull(boolean isNull, long value)
        {
            return new LongArrayBlock(1, isNull ? Optional.of(new long[1]) : Optional.empty(), new long[] {value});
        }
    }

    /** Frees the memory. Sinks and sources that are still in use stop. Can be called repeatedly */
    public void close()
    {
        memoryLock.writeLock().lock();
        try {
            if (closed) {
                return;
            }
            closed = true;
        }
        finally {
            memoryLock.writeLock().unlock();
        }
        wakeAll();
        // after everything that was submitted before
        GPU_THREAD.execute(() -> {
            if (aggregation != null) {
                aggregation.close();
            }
            MEMORY_GATE.release(memoryClient);
            synchronized (this) {
                for (ChunkState state : chunks) {
                    state.chunk.release(!state.hasNulls);
                }
                chunks.clear();
                free.clear();
                passed.clear();
                current = null;
            }
        });
    }
}
