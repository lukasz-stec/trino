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

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.atomic.AtomicInteger;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/**
 * The native library (gpu_groupby.cu) and what all GPU aggregations of the process share: the one
 * thread that uses the GPU, and buffers in pinned memory, which are slow to allocate.
 */
final class GpuLibrary
{
    static final int CHUNK_ROWS = Integer.getInteger("gpu.chunk-rows", 1 << 20);   // 1M rows: 16 MB
    static final long BUFFER_ROWS = Long.getLong("gpu.buffer-rows", 16_000_000);
    static final int RESULT_ROWS = 128 * 1024;
    static final int SUM_OVERFLOW = 2;

    /** Runs everything that uses the GPU, so batches of concurrent queries take turns */
    static final ScheduledExecutorService GPU_THREAD = Executors.newSingleThreadScheduledExecutor(
            Thread.ofPlatform().daemon().name("gpu-aggregation").factory());

    private static final ConcurrentLinkedQueue<Chunk> IDLE_CHUNKS = new ConcurrentLinkedQueue<>();
    private static final ConcurrentLinkedQueue<ResultBuffer> IDLE_RESULT_BUFFERS = new ConcurrentLinkedQueue<>();

    private static final MethodHandle ERROR;
    private static final MethodHandle CHUNK_OPEN;
    private static final MethodHandle CHUNK_KEYS;
    private static final MethodHandle CHUNK_VALUES;
    private static final MethodHandle CHUNK_VALID;
    private static final MethodHandle CHUNK_COUNTS;
    private static final MethodHandle CHUNK_LOAD;
    private static final MethodHandle RESULT_OPEN;
    private static final MethodHandle MEMORY;
    private static final MethodHandle MEMORY_AVAILABLE;
    private static final MethodHandle AGG_NEED;
    private static final MethodHandle AGG_VICTIMS;
    private static final MethodHandle AGG_DROPPED;
    private static final MethodHandle AGG_OPEN;
    private static final MethodHandle AGG_ADD;
    private static final MethodHandle AGG_REDUCTION;
    private static final MethodHandle AGG_FINISH;
    private static final MethodHandle AGG_READ;
    private static final MethodHandle AGG_CLOSE;

    static {
        Path path = Path.of(System.getProperty("gpu.library", System.getProperty("user.home") + "/trino_jmh_build/libgpu_groupby.so"));
        SymbolLookup symbols = SymbolLookup.libraryLookup(path, Arena.global());
        ERROR = handle(symbols, "gpu_error", ADDRESS);
        CHUNK_OPEN = handle(symbols, "gpu_chunk_open", JAVA_INT, JAVA_LONG, ADDRESS);
        CHUNK_KEYS = handle(symbols, "gpu_chunk_keys", ADDRESS, ADDRESS);
        CHUNK_VALUES = handle(symbols, "gpu_chunk_values", ADDRESS, ADDRESS);
        CHUNK_VALID = handle(symbols, "gpu_chunk_valid", ADDRESS, ADDRESS);
        CHUNK_LOAD = handle(symbols, "gpu_chunk_load", JAVA_INT, ADDRESS, JAVA_LONG, JAVA_INT, JAVA_INT, JAVA_INT);
        CHUNK_COUNTS = handle(symbols, "gpu_chunk_counts", JAVA_INT, ADDRESS, ADDRESS, ADDRESS);
        RESULT_OPEN = handle(symbols, "gpu_result_open", JAVA_INT, JAVA_LONG, ADDRESS, ADDRESS);
        MEMORY = handle(symbols, "gpu_memory", JAVA_INT, ADDRESS, ADDRESS);
        MEMORY_AVAILABLE = handle(symbols, "gpu_memory_available", JAVA_INT, ADDRESS);
        AGG_NEED = handle(symbols, "gpu_agg_need", JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT, ADDRESS);
        AGG_VICTIMS = handle(symbols, "gpu_agg_victims", JAVA_INT, ADDRESS, JAVA_LONG);
        AGG_DROPPED = handle(symbols, "gpu_agg_dropped", JAVA_INT, ADDRESS);
        // less than there is, for tests
        long maxMemory = Long.getLong("gpu.max-memory", Long.MAX_VALUE);
        check(invoke(() -> (int) handle(symbols, "gpu_memory_limit", JAVA_INT, JAVA_LONG).invokeExact(maxMemory)));
        AGG_OPEN = handle(symbols, "gpu_agg_open", JAVA_INT, JAVA_LONG, JAVA_INT, JAVA_INT, ADDRESS);
        AGG_REDUCTION = handle(symbols, "gpu_agg_reduction", JAVA_INT, ADDRESS, ADDRESS, ADDRESS);
        AGG_ADD = handle(symbols, "gpu_agg_add", JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_INT);
        AGG_FINISH = handle(symbols, "gpu_agg_finish", JAVA_INT, ADDRESS, ADDRESS, ADDRESS);
        AGG_READ = handle(symbols, "gpu_agg_read", JAVA_INT, ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG);
        AGG_CLOSE = handle(symbols, "gpu_agg_close", JAVA_INT, ADDRESS);
    }

    private GpuLibrary() {}

    private static MethodHandle handle(SymbolLookup symbols, String name, MemoryLayout result, MemoryLayout... arguments)
    {
        return Linker.nativeLinker().downcallHandle(symbols.find(name).orElseThrow(), FunctionDescriptor.of(result, arguments));
    }

    private interface NativeCall<T>
    {
        T call()
                throws Throwable;
    }

    private static <T> T invoke(NativeCall<T> call)
    {
        try {
            return call.call();
        }
        catch (RuntimeException | Error e) {
            throw e;
        }
        catch (Throwable e) {
            throw new RuntimeException(e);
        }
    }

    /** Must run on the thread that made the failed call */
    private static void check(int status)
    {
        if (status != 0) {
            String message = invoke(() -> (MemorySegment) ERROR.invokeExact()).reinterpret(Long.MAX_VALUE).getString(0);
            throw new GpuException(message);
        }
    }

    static final class GpuException
            extends RuntimeException
    {
        GpuException(String message)
        {
            super(message);
        }
    }

    /** Rows on their way to the GPU, in pinned memory */
    static final class Chunk
    {
        private final MemorySegment handle;
        final MemorySegment keys;
        final MemorySegment values;
        final MemorySegment valid;   // 1 byte per row; 1 unless the value is null. Reset by add()
        // Only for merging partial results
        MemorySegment counts;
        MemorySegment valueCounts;

        private Chunk()
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ADDRESS);
                check(invoke(() -> (int) CHUNK_OPEN.invokeExact((long) CHUNK_ROWS, out)));
                handle = out.get(ADDRESS, 0);
            }
            keys = invoke(() -> (MemorySegment) CHUNK_KEYS.invokeExact(handle)).reinterpret((long) CHUNK_ROWS * Long.BYTES);
            values = invoke(() -> (MemorySegment) CHUNK_VALUES.invokeExact(handle)).reinterpret((long) CHUNK_ROWS * Long.BYTES);
            valid = invoke(() -> (MemorySegment) CHUNK_VALID.invokeExact(handle)).reinterpret(CHUNK_ROWS);
        }

        static Chunk take()
        {
            Chunk chunk = IDLE_CHUNKS.poll();
            return chunk != null ? chunk : new Chunk();
        }

        void allocateCounts()
        {
            if (counts != null) {
                return;
            }
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outCounts = arena.allocate(ADDRESS);
                MemorySegment outValueCounts = arena.allocate(ADDRESS);
                check(invoke(() -> (int) CHUNK_COUNTS.invokeExact(handle, outCounts, outValueCounts)));
                valueCounts = outValueCounts.get(ADDRESS, 0).reinterpret((long) CHUNK_ROWS * Long.BYTES);
                counts = outCounts.get(ADDRESS, 0).reinterpret((long) CHUNK_ROWS * Long.BYTES);
            }
        }

        /**
         * The chunk must not be in use by the GPU or any thread. Chunks are never freed: there are at most as
         * many as were in use at the same time, and allocating pinned memory is slow.
         */
        void release(boolean clean)
        {
            if (!clean) {
                valid.fill((byte) 1);
            }
            IDLE_CHUNKS.add(this);
        }

        /** Starts copying to the GPU */
        void load(int rows, boolean hasValues, boolean hasNulls, boolean merging)
        {
            check(invoke(() -> (int) CHUNK_LOAD.invokeExact(handle, (long) rows, hasValues ? 1 : 0, hasNulls ? 1 : 0, merging ? 1 : 0)));
        }
    }

    /** Pinned memory for reading results: a column of n values after the other */
    static final class ResultBuffer
    {
        private final MemorySegment handle;
        final MemorySegment data;

        private ResultBuffer()
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ADDRESS);
                MemorySegment outData = arena.allocate(ADDRESS);
                check(invoke(() -> (int) RESULT_OPEN.invokeExact((long) RESULT_ROWS, out, outData)));
                handle = out.get(ADDRESS, 0);
                data = outData.get(ADDRESS, 0).reinterpret(4L * RESULT_ROWS * Long.BYTES);
            }
        }

        static ResultBuffer take()
        {
            ResultBuffer buffer = IDLE_RESULT_BUFFERS.poll();
            return buffer != null ? buffer : new ResultBuffer();
        }

        void release()
        {
            IDLE_RESULT_BUFFERS.add(this);
        }
    }

    /** The most GPU memory that aggregations have used at one time since the last call, without the chunks */
    static long peakMemory()
    {
        return CompletableFuture.supplyAsync(() -> memory().peak(), GPU_THREAD).join();
    }

    /** used: now, peak: at most since the last call */
    record Memory(long used, long peak) {}

    /** Only on GPU_THREAD */
    static Memory memory()
    {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment used = arena.allocate(JAVA_LONG);
            MemorySegment peak = arena.allocate(JAVA_LONG);
            check(invoke(() -> (int) MEMORY.invokeExact(used, peak)));
            return new Memory(used.get(JAVA_LONG, 0), peak.get(JAVA_LONG, 0));
        }
    }

    /** Bytes that aggregations can still allocate, considering everything that uses the GPU. Only on GPU_THREAD */
    static long availableMemory()
    {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment out = arena.allocate(JAVA_LONG);
            check(invoke(() -> (int) MEMORY_AVAILABLE.invokeExact(out)));
            return out.get(JAVA_LONG, 0);
        }
    }

    /** One aggregation in GPU memory. Everything except read must be called on GPU_THREAD */
    static final class NativeAggregation
    {
        private final MemorySegment handle;
        static final AtomicInteger OPEN = new AtomicInteger();

        private long groups;
        private boolean wide;

        /** merging: the input is partial results */
        NativeAggregation(boolean hasValues, boolean merging)
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(ADDRESS);
                check(invoke(() -> (int) AGG_OPEN.invokeExact(BUFFER_ROWS, hasValues ? 1 : 0, merging ? 1 : 0, out)));
                OPEN.incrementAndGet();
                handle = out.get(ADDRESS, 0);
            }
        }

        void add(Chunk chunk, int rows, boolean hasNulls)
        {
            check(invoke(() -> (int) AGG_ADD.invokeExact(handle, chunk.handle, (long) rows, hasNulls ? 1 : 0)));
        }

        /** At most this much memory is allocated by the next add, or by opening an aggregation (null) for it */
        static long memoryToAdd(NativeAggregation aggregation, Chunk chunk, int rows, boolean hasNulls)
        {
            return need(aggregation, chunk.handle, rows, hasNulls);
        }

        /** If memory runs out during the work, these aggregations are dropped, the first ones first */
        static void runWithVictims(List<NativeAggregation> victims, Runnable work)
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment handles = arena.allocate(ADDRESS, Math.max(1, victims.size()));
                for (int i = 0; i < victims.size(); i++) {
                    handles.setAtIndex(ADDRESS, i, victims.get(i).handle);
                }
                check(invoke(() -> (int) AGG_VICTIMS.invokeExact(handles, (long) victims.size())));
                try {
                    work.run();
                }
                finally {
                    check(invoke(() -> (int) AGG_VICTIMS.invokeExact(MemorySegment.NULL, 0L)));
                }
            }
        }

        /** Then it can only be closed */
        boolean isDropped()
        {
            return invoke(() -> (int) AGG_DROPPED.invokeExact(handle)) != 0;
        }

        long memoryToFinish()
        {
            return need(this, MemorySegment.NULL, 0, false);
        }

        private static long need(NativeAggregation aggregation, MemorySegment chunk, long rows, boolean hasNulls)
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment out = arena.allocate(JAVA_LONG);
                MemorySegment handle = aggregation == null ? MemorySegment.NULL : aggregation.handle;
                check(invoke(() -> (int) AGG_NEED.invokeExact(handle, chunk, rows, hasNulls ? 1 : 0, out)));
                return out.get(JAVA_LONG, 0);
            }
        }

        /** Whether there have been enough rows to tell, and there are more groups than this fraction of them */
        boolean isMostlyUnique(double threshold)
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outRows = arena.allocate(JAVA_LONG);
                MemorySegment outGroups = arena.allocate(JAVA_LONG);
                check(invoke(() -> (int) AGG_REDUCTION.invokeExact(handle, outRows, outGroups)));
                long rows = outRows.get(JAVA_LONG, 0);
                return rows >= 2 * BUFFER_ROWS && outGroups.get(JAVA_LONG, 0) > threshold * rows;
            }
        }

        /** Returns false if a sum does not fit into a bigint */
        boolean finish()
        {
            try (Arena arena = Arena.ofConfined()) {
                MemorySegment outGroups = arena.allocate(JAVA_LONG);
                MemorySegment outWide = arena.allocate(JAVA_INT);
                int status = invoke(() -> (int) AGG_FINISH.invokeExact(handle, outGroups, outWide));
                if (status == SUM_OVERFLOW) {
                    return false;
                }
                check(status);
                groups = outGroups.get(JAVA_LONG, 0);
                wide = outWide.get(JAVA_INT, 0) != 0;
                return true;
            }
        }

        long groups()
        {
            return groups;
        }

        /** Whether count(value) can differ from count(*), i.e. there were null values */
        boolean hasValueCounts()
        {
            return wide;
        }

        /** Columns: key, count(*), sum, and count(value) if hasValueCounts() */
        void read(ResultBuffer buffer, long from, int count)
        {
            check(invoke(() -> (int) AGG_READ.invokeExact(handle, buffer.handle, from, (long) count)));
        }

        void close()
        {
            OPEN.decrementAndGet();
            check(invoke(() -> (int) AGG_CLOSE.invokeExact(handle)));
        }
    }

    static void setInvalid(Chunk chunk, int row)
    {
        chunk.valid.set(JAVA_BYTE, row, (byte) 0);
    }

    static boolean isValid(Chunk chunk, int row)
    {
        return chunk.valid.get(JAVA_BYTE, row) != 0;
    }

    static void setAllValid(Chunk chunk, int rows)
    {
        chunk.valid.asSlice(0, rows).fill((byte) 1);
    }
}
