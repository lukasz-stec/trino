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
// Incremental group-by, the way Trino's HashAggregationOperator works: there is a persistent
// state, initially empty, and every incoming page updates it.
//
//     SELECT key, count(*), sum(value) FROM t GROUP BY key
//
// Pages start in ordinary (pageable) CPU memory. Because a page is far too small to be worth a
// round trip to the GPU, pages are merged into batches first:
//
//     pages -> gather (CPU copies them into small pinned buffers) -> copy (PCIe) into a batch in
//     GPU memory -> aggregate -> state
//
// The number of keys is not known to any algorithm except "cudf stream" (its API requires a
// maximum). State grows when it is full.
//
// Algorithms (--algos):
//   group-ids  the design of Trino's BigintGroupByHash, rewritten for the GPU: key -> group ID table, then count[id]++, sum[id]+=v
//   basic      linear probing, separate key/count/sum arrays
//   aos        32-byte slot with key+count+sum, duplicates combined per warp
//   smem       aos + pre-aggregation in shared memory per block
//   part       radix-partition the batch, then smem on a table ordered by hash, so that each
//              block touches only a small region of the table
//   sort       sorted runs: sort + reduce each batch, merge runs of similar size (like an LSM tree)
//   stream16   StreamAgg: smem that switches to partitioned hash; buffers up to 16M rows
//   stream128  the same with a 128M-row buffer (faster, 4 GB more memory)
//   cudf merge   libcudf groupby per batch, partial results merged when they outgrow the state
//   cudf stream  libcudf streaming_groupby; needs the maximum number of keys in advance
//   cpu        the same design in C++ on one CPU core; no copying. No Trino code runs here
//
// Measurements:
//   gather/copy/agg/finish/back  each step on its own, waiting for the GPU after each
//   pipelined   wall time with gather+copy of the next batch overlapping aggregation
//   GPU busy    sum of kernel times on the GPU (CUPTI), a separate run
//   core-ms     sum over kernels of time * min(blocks, cores): GPU core time reserved. An upper
//               bound, since a core counts as used while a kernel has work left anywhere
//   peak GB     GPU memory held by the algorithm, without the batches
//   --op ids    only keys -> group IDs, no values and accumulators (group-ids and cpu only). The same
//               as addPages in Trino's BenchmarkGroupByHash; see run_jmh.sh
//   --sms       repeats the run confined to N GPU cores (SMs) with a green context
//
// Build:  see build.sh (libcudf is optional: -DWITH_CUDF)

#include "groupby_common.cuh"

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include <cuda.h>
#include <cupti.h>

#ifdef WITH_CUDF
#include <cudf/aggregation.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#endif

#define CUPTI_CHECK(call)                                                                      \
    do {                                                                                       \
        CUptiResult err_ = (call);                                                             \
        if (err_ != CUPTI_SUCCESS) {                                                           \
            const char* msg_ = "";                                                             \
            cuptiGetResultString(err_, &msg_);                                                 \
            fprintf(stderr, "CUPTI error %s at %s:%d\n", msg_, __FILE__, __LINE__);            \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)
#define CU_CHECK(call)                                                                         \
    do {                                                                                       \
        CUresult err_ = (call);                                                                \
        if (err_ != CUDA_SUCCESS) {                                                            \
            fprintf(stderr, "CUDA driver error %d at %s:%d\n", (int)err_, __FILE__, __LINE__); \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

using Clock = std::chrono::steady_clock;
static double msSince(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

static bool gIdsOnly = false;   // --op ids: only assign group IDs (group-ids, cpu)
static int gSms = 0;   // GPU cores available to kernels (lower inside a green context)

// Number of blocks for n rows: all cores for big inputs, only as many as needed for small ones
static int rowBlocks(u64 n)  { return (int)std::max<u64>(1, std::min<u64>(gSms * 8, (n + BLOCK - 1) / BLOCK)); }
static int smemBlocks(u64 n) { return (int)std::max<u64>(1, std::min<u64>(gSms * 2, (n + 2047) / 2048)); }

// ===========================================================================
// Interface of all algorithms
// ===========================================================================
struct Result { const u64 *keys, *cnt, *sum; u64 groups; };   // GPU memory (cpu: CPU memory)

struct Aggregator {
    virtual ~Aggregator() = default;
    virtual void add(const u64* keys, const i64* vals, u64 n) = 0;   // batch in GPU memory
    virtual Result finish() = 0;                                     // valid until destruction
};

// ===========================================================================
// Growing hash tables
//
// Inserting never fails: once a table holds `limit` groups, entries with new keys go to a retry
// list; the host then grows the table and inserts the list. Threads already past the check can
// overshoot the limit by one group each, so the smallest table has far more free slots than
// there are threads.
// ===========================================================================
//
// Probing is limited too. A partitioned batch arrives in table order, so a big batch can pack one
// region of a small table completely full long before the table as a whole reaches its limit, and
// linear probing would then crawl through that region. At 50% load a hash practically never
// needs this many probes (the chance falls by about 0.82x per probe).
constexpr int MAX_PROBES = 128;
constexpr u64 MIN_SLOTS = 1ULL << 20;   // max. load 50% -> 512K free slots; there are 143K threads
struct TableCounters { u64 groups, retry; };

// "Coded" tables store code(key) instead of the key and use its top bits as the slot, so a batch
// sorted by code visits the table in order. code is a bijection with code(EMPTY) == EMPTY.
__host__ __device__ __forceinline__ u64 encodeKey(u64 k) { return fmix64(k) ^ fmix64(EMPTY) ^ EMPTY; }
__host__ __device__ __forceinline__ u64 decodeKey(u64 c) { return unfmix64(c ^ fmix64(EMPTY) ^ EMPTY); }

struct AosView {
    Slot* t;
    __device__ __forceinline__ u64* key(u64 i) const { return &t[i].key; }
    __device__ __forceinline__ void add(u64 i, u64 c, u64 s) const { atomicAdd(&t[i].cnt, c); atomicAdd(&t[i].sum, s); }
    __device__ __forceinline__ void set(u64 i, u64 c, u64 s) const { t[i].cnt = c; t[i].sum = s; }
    __device__ __forceinline__ void clear(u64 i) const { t[i] = Slot{EMPTY, 0, 0, 0}; }
    __device__ __forceinline__ Agg get(u64 i) const { return Agg{t[i].cnt, t[i].sum}; }
};
struct SoaView {
    u64 *k, *c, *s;
    __device__ __forceinline__ u64* key(u64 i) const { return &k[i]; }
    __device__ __forceinline__ void add(u64 i, u64 cc, u64 ss) const { atomicAdd(&c[i], cc); atomicAdd(&s[i], ss); }
    __device__ __forceinline__ void set(u64 i, u64 cc, u64 ss) const { c[i] = cc; s[i] = ss; }
    __device__ __forceinline__ void clear(u64 i) const { k[i] = EMPTY; c[i] = 0; s[i] = 0; }
    __device__ __forceinline__ Agg get(u64 i) const { return Agg{c[i], s[i]}; }
};

template <class View, bool Coded>
struct GrowSink {
    View t;
    u64 cap, limit;   // cap is a power of two
    int shift;        // 64 - log2(cap)
    TableCounters* counters;
    u64* retryKeys;
    Agg* retryAggs;

    __device__ __forceinline__ u64 firstSlot(u64 k) const { return Coded ? k >> shift : fmix64(k) & (cap - 1); }
    __device__ __forceinline__ void upsert(u64 k, u64 c, u64 s) const {
        u64 i = firstSlot(k);
        for (int probe = 0;; probe++) {
            u64 cur = *t.key(i);
            if (cur == k) break;
            if (probe == MAX_PROBES || (cur == EMPTY && *(volatile u64*)&counters->groups >= limit)) {
                u64 pos = atomicAdd(&counters->retry, 1ULL);
                retryKeys[pos] = k;
                retryAggs[pos] = Agg{c, s};
                return;
            }
            if (cur == EMPTY) {
                u64 prev = atomicCAS(t.key(i), EMPTY, k);
                if (prev == EMPTY) { atomicAdd(&counters->groups, 1ULL); break; }
                if (prev == k) break;
            }
            i = (i + 1) & (cap - 1);
        }
        t.add(i, c, s);
    }
    // For rehashing: k is not in the table and there is room
    __device__ __forceinline__ void insertNew(u64 k, Agg a) const {
        u64 i = firstSlot(k);
        while (atomicCAS(t.key(i), EMPTY, k) != EMPTY) i = (i + 1) & (cap - 1);
        t.set(i, a.cnt, a.sum);
    }
};

template <class View>
__global__ void clearTable(View t, u64 cap) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += stride) t.clear(i);
}

template <class Sink>
__global__ void insertRows(const u64* __restrict__ keys, const i64* __restrict__ vals, u64 n, Sink sink) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sink.upsert(keys[i], 1, (u64)vals[i]);
}

template <class Sink>
__global__ void insertAggs(const u64* __restrict__ keys, const Agg* __restrict__ aggs, u64 n, Sink sink) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sink.upsert(keys[i], aggs[i].cnt, aggs[i].sum);
}

template <class View, class Sink>
__global__ void rehash(View from, u64 cap, Sink to) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += stride) {
        u64 k = *from.key(i);
        if (k != EMPTY) to.insertNew(k, from.get(i));
    }
}

template <class View, bool Coded>
__global__ void compactTable(View t, u64 cap, u64* oKeys, u64* oCnt, u64* oSum, u64* counter) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 base = (u64)blockIdx.x * blockDim.x; base < cap; base += stride) {
        u64 i = base + threadIdx.x;
        u64 k = i < cap ? *t.key(i) : EMPTY;
        bool valid = k != EMPTY;
        u64 pos = warpReserve(valid, counter);
        if (valid) {
            Agg a = t.get(i);
            oKeys[pos] = Coded ? decodeKey(k) : k;
            oCnt[pos] = a.cnt;
            oSum[pos] = a.sum;
        }
    }
}

__global__ void encodeKeys(const u64* __restrict__ keys, u64* __restrict__ out, u64 n) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) out[i] = encodeKey(keys[i]);
}

struct AosStore {
    using View = AosView;
    DeviceBuffer<Slot> t;
    void reserve(u64 cap) { t.reserve(cap); }
    View view() const { return {t.p}; }
};
struct SoaStore {
    using View = SoaView;
    DeviceBuffer<u64> k, c, s;
    void reserve(u64 cap) { k.reserve(cap); c.reserve(cap); s.reserve(cap); }
    View view() const { return {k.p, c.p, s.p}; }
};

enum class Insert { Rows, Warp, Smem, Part };
constexpr u64 PART_CHUNK = 4096;   // rows per block after partitioning

template <class Store, Insert mode>
class HashAgg : public Aggregator {
    static constexpr bool Coded = mode == Insert::Part;
    using Sink = GrowSink<typename Store::View, Coded>;
    Store table;
    u64 cap = 0, groups = 0;
    DeviceBuffer<TableCounters> counters;
    DeviceBuffer<u64> retryKeys[2], outKeys, outCnt, outSum, code[2];
    DeviceBuffer<Agg> retryAggs[2];
    DeviceBuffer<i64> partVals;
    DeviceBuffer<char> temp;

    static int log2(u64 x) { int b = 0; while ((1ULL << b) < x) b++; return b; }

    void newTable(u64 newCap) {
        cap = newCap;
        table.reserve(cap);
        clearTable<<<gSms * 8, BLOCK>>>(table.view(), cap);
    }
    Sink sink(int retry) {
        return Sink{table.view(), cap, cap / 2, 64 - log2(cap), counters.p, retryKeys[retry].p, retryAggs[retry].p};
    }
    // The retry list may hold many duplicates, so its length only bounds the number of new
    // groups. Grow at most 8x at a time, then look again.
    void grow(u64 retries) {
        u64 want = std::min(groups + retries, groups * 8);
        u64 newCap = cap * 2;
        while (newCap / 2 < want) newCap *= 2;
        Store old = std::move(table);
        u64 oldCap = cap;
        table = Store();
        newTable(newCap);
        rehash<<<gSms * 8, BLOCK>>>(old.view(), oldCap, sink(0));
    }
    void partition(const u64*& keys, const i64*& vals, u64 n) {
        for (auto& c : code) c.reserve(n);
        partVals.reserve(n);
        encodeKeys<<<rowBlocks(n), BLOCK>>>(keys, code[0].p, n);
        int bits = cap <= MIN_SLOTS ? 8 : 16;   // one or two radix passes
        size_t bytes = 0;
        CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, code[0].p, code[1].p, vals, partVals.p, (int)n, 64 - bits, 64));
        temp.reserve(bytes);
        CHECK(cub::DeviceRadixSort::SortPairs(temp.p, bytes, code[0].p, code[1].p, vals, partVals.p, (int)n, 64 - bits, 64));
        keys = code[1].p;
        vals = partVals.p;
    }

public:
    HashAgg() {
        counters.reserve(1);
        CHECK(cudaMemsetAsync(counters.p, 0, sizeof(TableCounters)));
        newTable(MIN_SLOTS);
    }

    void add(const u64* keys, const i64* vals, u64 n) override {
        if (mode == Insert::Part) partition(keys, vals, n);
        int cur = 0;
        retryKeys[0].reserve(n);
        retryAggs[0].reserve(n);
        if constexpr (mode == Insert::Rows) insertRows<<<rowBlocks(n), BLOCK>>>(keys, vals, n, sink(0));
        if constexpr (mode == Insert::Warp) aosWarpInsert<<<rowBlocks(n), BLOCK>>>(keys, vals, n, sink(0));
        if constexpr (mode == Insert::Smem) smemInsert<<<smemBlocks(n), BLOCK>>>(keys, vals, n, 0, sink(0));
        if constexpr (mode == Insert::Part)
            smemInsert<<<(unsigned)((n + PART_CHUNK - 1) / PART_CHUNK), BLOCK>>>(keys, vals, n, PART_CHUNK, sink(0));
        while (true) {
            CHECK(cudaGetLastError());
            TableCounters c;
            CHECK(cudaMemcpy(&c, counters.p, sizeof(c), cudaMemcpyDeviceToHost));
            groups = c.groups;
            if (!c.retry) break;
            grow(c.retry);
            CHECK(cudaMemsetAsync(&counters.p->retry, 0, sizeof(u64)));
            retryKeys[1 - cur].reserve(c.retry);
            retryAggs[1 - cur].reserve(c.retry);
            insertAggs<<<rowBlocks(c.retry), BLOCK>>>(retryKeys[cur].p, retryAggs[cur].p, c.retry, sink(1 - cur));
            cur = 1 - cur;
        }
    }

    Result finish() override {
        outKeys.reserve(groups); outCnt.reserve(groups); outSum.reserve(groups);
        CHECK(cudaMemsetAsync(&counters.p->retry, 0, sizeof(u64)));   // used as the output cursor
        compactTable<typename Store::View, Coded><<<gSms * 8, BLOCK>>>(table.view(), cap, outKeys.p, outCnt.p, outSum.p,
                                                                      &counters.p->retry);
        CHECK(cudaMemsetAsync(&counters.p->retry, 0, sizeof(u64)));
        return {outKeys.p, outCnt.p, outSum.p, groups};
    }
};

// ===========================================================================
// group-ids: like BigintGroupByHash.getGroupIds() followed by the accumulators
//
// Group IDs are dense, so the state is a small table (key -> group ID) plus one array per
// accumulator, and the result needs no compaction. Rehashing reinserts keysByGroup.
// ===========================================================================
struct __align__(16) IdSlot { u64 key, id; };
constexpr unsigned NO_GROUP = ~0u, IS_SLOT = 1u << 31;

// ids[i] = IS_SLOT | slot of row i, or NO_GROUP if the table is full. The caller resolves slots
// to IDs in a second kernel, so nobody has to wait for an ID that is being assigned.
__global__ void findSlots(const u64* __restrict__ keys, u64 n, IdSlot* t, u64 cap, u64 limit, TableCounters* counters,
                          u64* keysByGroup, unsigned* ids, bool retry) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) {
        if (retry && ids[r] != NO_GROUP) continue;
        u64 k = keys[r];
        u64 i = fmix64(k) & (cap - 1);
        while (true) {
            u64 cur = t[i].key;
            if (cur == k) { ids[r] = IS_SLOT | (unsigned)i; break; }
            if (cur == EMPTY) {
                if (*(volatile u64*)&counters->groups >= limit) {
                    ids[r] = NO_GROUP;
                    if (!*(volatile u64*)&counters->retry) counters->retry = 1;
                    break;
                }
                u64 prev = atomicCAS(&t[i].key, EMPTY, k);
                if (prev == EMPTY) {
                    u64 id = atomicAdd(&counters->groups, 1ULL);
                    t[i].id = id;
                    keysByGroup[id] = k;
                }
                if (prev == EMPTY || prev == k) { ids[r] = IS_SLOT | (unsigned)i; break; }
            }
            i = (i + 1) & (cap - 1);
        }
    }
}
__global__ void slotsToIds(unsigned* ids, u64 n, const IdSlot* t) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride)
        if (ids[r] != NO_GROUP && (ids[r] & IS_SLOT)) ids[r] = (unsigned)t[ids[r] & ~IS_SLOT].id;
}
__global__ void countAccumulator(const unsigned* __restrict__ ids, u64 n, u64* cnt) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) atomicAdd(&cnt[ids[r]], 1ULL);
}
__global__ void sumAccumulator(const unsigned* __restrict__ ids, const i64* __restrict__ vals, u64 n, u64* sum) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) atomicAdd(&sum[ids[r]], (u64)vals[r]);
}
__global__ void rehashGroups(const u64* __restrict__ keysByGroup, u64 groups, IdSlot* t, u64 cap) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 g = (u64)blockIdx.x * blockDim.x + threadIdx.x; g < groups; g += stride) {
        u64 k = keysByGroup[g];
        u64 i = fmix64(k) & (cap - 1);
        while (atomicCAS(&t[i].key, EMPTY, k) != EMPTY) i = (i + 1) & (cap - 1);
        t[i].id = g;
    }
}

class GroupIdsAgg : public Aggregator {
    DeviceBuffer<IdSlot> table;
    DeviceBuffer<TableCounters> counters;
    DeviceBuffer<u64> keysByGroup, cnt, sum;
    DeviceBuffer<unsigned> ids;
    u64 cap = 0, groups = 0, maxGroups = 0;

    void resize(u64 newCap) {
        u64 oldMax = maxGroups;
        cap = newCap;
        maxGroups = cap / 2 + (u64)gSms * 8 * BLOCK;   // limit + possible overshoot
        keysByGroup.grow(maxGroups, groups);
        cnt.grow(maxGroups, oldMax);
        sum.grow(maxGroups, oldMax);
        CHECK(cudaMemsetAsync(cnt.p + oldMax, 0, (maxGroups - oldMax) * sizeof(u64)));
        CHECK(cudaMemsetAsync(sum.p + oldMax, 0, (maxGroups - oldMax) * sizeof(u64)));
        table.reserve(cap);
        CHECK(cudaMemsetAsync(table.p, 0xFF, cap * sizeof(IdSlot)));
        if (groups) rehashGroups<<<rowBlocks(groups), BLOCK>>>(keysByGroup.p, groups, table.p, cap);
    }

public:
    GroupIdsAgg() {
        counters.reserve(1);
        CHECK(cudaMemsetAsync(counters.p, 0, sizeof(TableCounters)));
        resize(MIN_SLOTS);
    }
    void add(const u64* keys, const i64* vals, u64 n) override {
        ids.reserve(n);
        for (bool retry = false;; retry = true) {
            findSlots<<<rowBlocks(n), BLOCK>>>(keys, n, table.p, cap, cap / 2, counters.p, keysByGroup.p, ids.p, retry);
            slotsToIds<<<rowBlocks(n), BLOCK>>>(ids.p, n, table.p);
            CHECK(cudaGetLastError());
            TableCounters c;
            CHECK(cudaMemcpy(&c, counters.p, sizeof(c), cudaMemcpyDeviceToHost));
            groups = c.groups;
            if (!c.retry) break;
            CHECK(cudaMemsetAsync(&counters.p->retry, 0, sizeof(u64)));
            resize(cap * (n > groups * 4 ? 8 : 2));   // big batches can bring many new groups
        }
        if (gIdsOnly) return;
        countAccumulator<<<rowBlocks(n), BLOCK>>>(ids.p, n, cnt.p);
        sumAccumulator<<<rowBlocks(n), BLOCK>>>(ids.p, vals, n, sum.p);
    }
    Result finish() override { return {keysByGroup.p, cnt.p, sum.p, groups}; }
};

// ===========================================================================
// sort: a stack of sorted runs. Each batch becomes a run; a run is merged with the one below
// when that is less than twice as large, so every group is merged only O(log batches) times.
// ===========================================================================
struct AggPlus {
    __host__ __device__ __forceinline__ Agg operator()(const Agg& a, const Agg& b) const { return {a.cnt + b.cnt, a.sum + b.sum}; }
};
struct ValueToAgg {
    __host__ __device__ __forceinline__ Agg operator()(i64 v) const { return {1, (u64)v}; }
};
__global__ void splitAggs(const Agg* __restrict__ a, u64 n, u64* __restrict__ cnt, u64* __restrict__ sum) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) { cnt[i] = a[i].cnt; sum[i] = a[i].sum; }
}

class SortAgg : public Aggregator {
    struct Run { DeviceBuffer<u64> keys; DeviceBuffer<Agg> aggs; u64 n = 0; };
    std::vector<Run> runs;
    DeviceBuffer<u64> tmpKeys, cnt, sum;
    DeviceBuffer<i64> tmpVals;
    DeviceBuffer<Agg> tmpAggs;
    DeviceBuffer<int> numRuns;
    DeviceBuffer<char> temp;

    template <class Values>
    void reduce(const u64* keys, Values vals, u64 n) {   // sorted input -> new run on the stack
        Run r;
        r.keys.reserve(n);
        r.aggs.reserve(n);
        size_t bytes = 0;
        CHECK(cub::DeviceReduce::ReduceByKey(nullptr, bytes, keys, r.keys.p, vals, r.aggs.p, numRuns.p, AggPlus{}, (int)n));
        temp.reserve(bytes);
        CHECK(cub::DeviceReduce::ReduceByKey(temp.p, bytes, keys, r.keys.p, vals, r.aggs.p, numRuns.p, AggPlus{}, (int)n));
        int g;
        CHECK(cudaMemcpy(&g, numRuns.p, sizeof(g), cudaMemcpyDeviceToHost));
        r.n = g;
        runs.push_back(std::move(r));
    }
    void mergeTop() {
        Run b = std::move(runs.back()); runs.pop_back();
        Run a = std::move(runs.back()); runs.pop_back();
        u64 n = a.n + b.n;
        tmpKeys.reserve(n);
        tmpAggs.reserve(n);
        size_t bytes = 0;
        cuda::std::less<u64> less;
        CHECK(cub::DeviceMerge::MergePairs(nullptr, bytes, a.keys.p, a.aggs.p, (int)a.n, b.keys.p, b.aggs.p, (int)b.n, tmpKeys.p, tmpAggs.p, less));
        temp.reserve(bytes);
        CHECK(cub::DeviceMerge::MergePairs(temp.p, bytes, a.keys.p, a.aggs.p, (int)a.n, b.keys.p, b.aggs.p, (int)b.n, tmpKeys.p, tmpAggs.p, less));
        a = Run();
        b = Run();
        reduce(tmpKeys.p, tmpAggs.p, n);
    }

public:
    SortAgg() { numRuns.reserve(1); }
    void add(const u64* keys, const i64* vals, u64 n) override {
        tmpKeys.reserve(n);
        tmpVals.reserve(n);
        size_t bytes = 0;
        CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, keys, tmpKeys.p, vals, tmpVals.p, (int)n, 0, 63));
        temp.reserve(bytes);
        CHECK(cub::DeviceRadixSort::SortPairs(temp.p, bytes, keys, tmpKeys.p, vals, tmpVals.p, (int)n, 0, 63));
        reduce(tmpKeys.p, cuda::make_transform_iterator((const i64*)tmpVals.p, ValueToAgg{}), n);
        while (runs.size() > 1 && runs[runs.size() - 2].n < 2 * runs.back().n) mergeTop();
    }
    Result finish() override {
        while (runs.size() > 1) mergeTop();
        Run& r = runs[0];
        cnt.reserve(r.n);
        sum.reserve(r.n);
        splitAggs<<<rowBlocks(r.n), BLOCK>>>(r.aggs.p, r.n, cnt.p, sum.p);
        return {r.keys.p, cnt.p, sum.p, r.n};
    }
};

// ===========================================================================
// stream: StreamAgg from groupby_common.cuh
// ===========================================================================
class StreamAdapter : public Aggregator {
    StreamAgg agg;
    u64 total = 0;
    DeviceBuffer<u64> k, c, s, g;
public:
    explicit StreamAdapter(u64 bufferRows) : agg(gSms, bufferRows) { g.reserve(1); }
    void add(const u64* keys, const i64* vals, u64 n) override { agg.addPage(keys, vals, n); total += n; }
    Result finish() override {
        u64 cap = std::min<u64>(total, 1ULL << 20), groups;
        while (true) {
            k.reserve(cap); c.reserve(cap); s.reserve(cap);
            groups = agg.finish(Output{k.p, c.p, s.p, g.p}, cap);
            if (groups <= cap) break;
            cap = groups;
        }
        return {k.p, c.p, s.p, groups};
    }
};

// ===========================================================================
// cpu: BigintGroupByHash and accumulators rewritten in C++, on one CPU core (75% max. load, as in Trino)
// ===========================================================================
class CpuAgg : public Aggregator {
    std::vector<int> table;      // slot -> group ID, -1 = empty
    std::vector<u64> tableKeys;
    std::vector<u64> keysByGroup, cnt, sum;
    std::vector<int> ids;
    u64 mask = 0;
    void resize(u64 cap) {
        table.assign(cap, -1);
        tableKeys.resize(cap);
        mask = cap - 1;
        for (u64 g = 0; g < keysByGroup.size(); g++) {
            u64 i = fmix64(keysByGroup[g]) & mask;
            while (table[i] >= 0) i = (i + 1) & mask;
            table[i] = (int)g;
            tableKeys[i] = keysByGroup[g];
        }
    }
public:
    CpuAgg() { resize(16384); }
    void add(const u64* keys, const i64* vals, u64 n) override {
        ids.resize(n);
        for (u64 r = 0; r < n; r++) {
            u64 k = keys[r], i = fmix64(k) & mask;
            while (table[i] >= 0 && tableKeys[i] != k) i = (i + 1) & mask;
            if (table[i] < 0) {
                table[i] = (int)keysByGroup.size();
                tableKeys[i] = k;
                keysByGroup.push_back(k);
                ids[r] = table[i];
                if (keysByGroup.size() * 4 > (mask + 1) * 3) resize((mask + 1) * 2);
            } else ids[r] = table[i];
        }
        cnt.resize(keysByGroup.size());
        sum.resize(keysByGroup.size());
        if (gIdsOnly) return;
        for (u64 r = 0; r < n; r++) cnt[ids[r]]++;
        for (u64 r = 0; r < n; r++) sum[ids[r]] += (u64)vals[r];
    }
    Result finish() override { return {keysByGroup.data(), cnt.data(), sum.data(), keysByGroup.size()}; }
};

// ===========================================================================
// libcudf
// ===========================================================================
#ifdef WITH_CUDF
static cudf::column_view int64View(const void* p, u64 n) {
    return cudf::column_view(cudf::data_type{cudf::type_id::INT64}, (cudf::size_type)n, p, nullptr, 0);
}
static std::unique_ptr<cudf::column> toInt64(std::unique_ptr<cudf::column> c) {
    if (c->type().id() == cudf::type_id::INT64) return c;
    return cudf::cast(c->view(), cudf::data_type{cudf::type_id::INT64});
}
static Result cudfResult(const cudf::table& t) {
    auto p = [&](int i) { return reinterpret_cast<const u64*>(t.get_column(i).view().data<int64_t>()); };
    return {p(0), p(1), p(2), (u64)t.num_rows()};
}

class CudfMergeAgg : public Aggregator {
    std::unique_ptr<cudf::table> state;
    std::vector<std::unique_ptr<cudf::table>> pending;
    u64 pendingRows = 0;

    template <class MakeCount>
    static std::unique_ptr<cudf::table> aggregate(cudf::column_view k, cudf::column_view c, cudf::column_view s, MakeCount makeCount) {
        cudf::groupby::groupby gb(cudf::table_view(std::vector<cudf::column_view>{k}));
        std::vector<cudf::groupby::aggregation_request> reqs(2);
        reqs[0].values = c;
        reqs[0].aggregations.push_back(makeCount());
        reqs[1].values = s;
        reqs[1].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        auto r = gb.aggregate(reqs);
        auto cols = r.first->release();
        cols.push_back(toInt64(std::move(r.second[0].results[0])));
        cols.push_back(std::move(r.second[1].results[0]));
        return std::make_unique<cudf::table>(std::move(cols));
    }
    void merge() {
        if (pending.empty()) return;
        std::vector<cudf::table_view> views;
        if (state) views.push_back(state->view());
        for (auto& p : pending) views.push_back(p->view());
        if (views.size() == 1) state = std::move(pending[0]);
        else {
            auto all = cudf::concatenate(views);
            pending.clear();
            state.reset();
            state = aggregate(all->view().column(0), all->view().column(1), all->view().column(2),
                              [] { return cudf::make_sum_aggregation<cudf::groupby_aggregation>(); });
        }
        pending.clear();
        pendingRows = 0;
    }
public:
    void add(const u64* keys, const i64* vals, u64 n) override {
        auto k = int64View(keys, n), v = int64View(vals, n);
        pending.push_back(aggregate(k, v, v, [] { return cudf::make_count_aggregation<cudf::groupby_aggregation>(); }));
        pendingRows += pending.back()->num_rows();
        // Merging costs as much as the state is large, so wait until it is worth it
        if (pendingRows >= std::max<u64>(state ? state->num_rows() : 0, 4000000) || pending.size() >= 1000) merge();
    }
    Result finish() override { merge(); return cudfResult(*state); }
};

class CudfStreamAgg : public Aggregator {
    std::unique_ptr<cudf::groupby::streaming_groupby> agg;
    std::unique_ptr<cudf::table> result;
public:
    explicit CudfStreamAgg(u64 maxKeys) {
        std::vector<cudf::size_type> keyColumns{0};
        std::vector<cudf::groupby::streaming_aggregation_request> reqs(2);
        reqs[0].column_index = 1;
        reqs[0].aggregation = cudf::make_count_aggregation<cudf::groupby_aggregation>();
        reqs[1].column_index = 1;
        reqs[1].aggregation = cudf::make_sum_aggregation<cudf::groupby_aggregation>();
        agg = std::make_unique<cudf::groupby::streaming_groupby>(keyColumns, reqs, (cudf::size_type)maxKeys);
    }
    void add(const u64* keys, const i64* vals, u64 n) override {
        agg->aggregate(cudf::table_view(std::vector<cudf::column_view>{int64View(keys, n), int64View(vals, n)}));
    }
    Result finish() override {
        auto r = agg->finalize();
        auto cols = r.first->release();
        cols.push_back(toInt64(std::move(r.second[0].results[0])));
        cols.push_back(toInt64(std::move(r.second[1].results[0])));
        result = std::make_unique<cudf::table>(std::move(cols));
        return cudfResult(*result);
    }
};
#endif

// ===========================================================================
// CUPTI: GPU time of all kernels and copies, including those inside CUB and libcudf
// ===========================================================================
struct Profile { double kernelMs = 0, coreMs = 0, memsetMs = 0, h2dMs = 0; u64 kernels = 0, h2dBytes = 0; std::map<std::string, std::pair<double, u64>> byKernel; };
static Profile gProfile;
static std::mutex gProfileMutex;

static void CUPTIAPI cuptiBufferRequested(uint8_t** buffer, size_t* size, size_t* maxRecords) {
    *size = 8 << 20;
    *buffer = (uint8_t*)aligned_alloc(8, *size);
    *maxRecords = 0;
}
static void CUPTIAPI cuptiBufferCompleted(CUcontext, uint32_t, uint8_t* buffer, size_t, size_t valid) {
    std::lock_guard<std::mutex> lock(gProfileMutex);
    CUpti_Activity* rec = nullptr;
    while (valid && cuptiActivityGetNextRecord(buffer, valid, &rec) == CUPTI_SUCCESS) {
        if (rec->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k = (CUpti_ActivityKernel12*)rec;
            double ms = (k->end - k->start) * 1e-6;
            double blocks = (double)k->gridX * k->gridY * k->gridZ;
            gProfile.kernelMs += ms;
            gProfile.coreMs += ms * std::min<double>(blocks, gSms);
            gProfile.kernels++;
            auto& e = gProfile.byKernel[k->name];
            e.first += ms;
            e.second++;
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto* m = (CUpti_ActivityMemcpy6*)rec;
            if (m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD) { gProfile.h2dMs += (m->end - m->start) * 1e-6; gProfile.h2dBytes += m->bytes; }
        } else if (rec->kind == CUPTI_ACTIVITY_KIND_MEMSET) {
            auto* m = (CUpti_ActivityMemset4*)rec;
            gProfile.memsetMs += (m->end - m->start) * 1e-6;
        }
    }
    free(buffer);
}
static const CUpti_ActivityKind PROFILE_KINDS[] = {CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, CUPTI_ACTIVITY_KIND_MEMCPY, CUPTI_ACTIVITY_KIND_MEMSET};

template <class F>
static Profile profiled(F&& f) {
    static bool registered = false;
    if (!registered) { CUPTI_CHECK(cuptiActivityRegisterCallbacks(cuptiBufferRequested, cuptiBufferCompleted)); registered = true; }
    CHECK(cudaDeviceSynchronize());
    gProfile = Profile();
    for (auto k : PROFILE_KINDS) CUPTI_CHECK(cuptiActivityEnable(k));
    f();
    CHECK(cudaDeviceSynchronize());
    for (auto k : PROFILE_KINDS) CUPTI_CHECK(cuptiActivityDisable(k));
    CUPTI_CHECK(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    return gProfile;
}

// Run f with all kernels confined to `sms` GPU cores
template <class F>
static void withCores(int sms, F&& f) {
    CUdevice dev;
    CUdevResource all, part, rest;
    CUdevResourceDesc desc;
    CUgreenCtx green;
    CUcontext ctx, old;
    unsigned groups = 1;
    devicePool.trim();
    CU_CHECK(cuDeviceGet(&dev, 0));
    CU_CHECK(cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM));
    CU_CHECK(cuDevSmResourceSplitByCount(&part, &groups, &all, &rest, 0, sms));
    CU_CHECK(cuDevResourceGenerateDesc(&desc, &part, 1));
    CU_CHECK(cuGreenCtxCreate(&green, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CU_CHECK(cuCtxFromGreenCtx(&ctx, green));
    CU_CHECK(cuCtxGetCurrent(&old));
    CU_CHECK(cuCtxSetCurrent(ctx));
    int before = gSms;
    gSms = part.sm.smCount;
    f();
    devicePool.trim();
    gSms = before;
    CU_CHECK(cuCtxSetCurrent(old));
    CU_CHECK(cuGreenCtxDestroy(green));
}

// ===========================================================================
// Getting pages to the GPU
// ===========================================================================
struct HostData { std::vector<u64> keys; std::vector<i64> vals; u64 n, page; };

// Copy the pages covering rows [from, from + n) one by one into a contiguous buffer
static void gatherPages(const HostData& d, u64 from, u64 n, u64* keys, i64* vals, int threads) {
    auto work = [&](u64 a, u64 b) {
        for (u64 i = a; i < b; i += d.page) {
            u64 c = std::min(d.page, b - i);
            memcpy(keys + i, d.keys.data() + from + i, c * sizeof(u64));
            if (!gIdsOnly) memcpy(vals + i, d.vals.data() + from + i, c * sizeof(i64));
        }
    };
    if (threads <= 1 || n < 500000) { work(0, n); return; }   // too small for starting threads
    std::vector<std::thread> pool;
    u64 per = (n / threads + d.page - 1) / d.page * d.page;
    for (int t = 0; t < threads; t++) {
        u64 a = std::min(n, t * per), b = t == threads - 1 ? n : std::min(n, a + per);
        pool.emplace_back(work, a, b);
    }
    for (auto& t : pool) t.join();
}

struct Batch {   // GPU memory for one batch
    u64* keys;
    i64* vals;
    cudaEvent_t copied;
    explicit Batch(u64 rows) {
        CHECK(cudaMalloc(&keys, rows * sizeof(u64)));
        CHECK(cudaMalloc(&vals, rows * sizeof(i64)));
        CHECK(cudaEventCreate(&copied));
    }
    ~Batch() { CHECK(cudaFree(keys)); CHECK(cudaFree(vals)); CHECK(cudaEventDestroy(copied)); }
    Batch(const Batch&) = delete;
    Batch& operator=(const Batch&) = delete;
};
constexpr int PIPELINE_DEPTH = 3;   // batches: being filled, waiting, being aggregated
using Batches = std::vector<std::unique_ptr<Batch>>;

// A few small pinned buffers through which batches of any size are copied to the GPU. Small,
// because gathering is about twice as fast while the buffers fit in the CPU's L3 cache.
class Staging {
    struct Chunk { u64* keys; i64* vals; cudaEvent_t copied; };
    std::vector<Chunk> chunks;
    size_t next = 0;
public:
    static constexpr u64 ROWS = 1 << 20;   // 16 MB
    Staging() : chunks(3) {
        for (auto& c : chunks) {
            CHECK(cudaHostAlloc(&c.keys, ROWS * sizeof(u64), cudaHostAllocDefault));
            CHECK(cudaHostAlloc(&c.vals, ROWS * sizeof(i64), cudaHostAllocDefault));
            CHECK(cudaEventCreate(&c.copied));
        }
    }
    ~Staging() {
        for (auto& c : chunks) { CHECK(cudaFreeHost(c.keys)); CHECK(cudaFreeHost(c.vals)); CHECK(cudaEventDestroy(c.copied)); }
    }
    // Rows [from, from + n) -> batch. If the times are given, waits for each copy to measure it;
    // otherwise gathering the next chunk overlaps the copy, and b.copied tells when all is done.
    void load(const HostData& d, u64 from, u64 n, Batch& b, int threads, cudaStream_t stream, double* gatherMs, double* copyMs) {
        u64 step = std::max<u64>(1, ROWS / d.page) * d.page;
        if (step > ROWS) step = ROWS;   // pages larger than a chunk are split
        for (u64 i = 0; i < n; i += step) {
            u64 m = std::min(step, n - i);
            Chunk& c = chunks[next];
            next = (next + 1) % chunks.size();
            CHECK(cudaEventSynchronize(c.copied));   // its previous copy
            auto t = Clock::now();
            gatherPages(d, from + i, m, c.keys, c.vals, threads);
            if (gatherMs) { *gatherMs += msSince(t); t = Clock::now(); }
            CHECK(cudaMemcpyAsync(b.keys + i, c.keys, m * sizeof(u64), cudaMemcpyHostToDevice, stream));
            if (!gIdsOnly) CHECK(cudaMemcpyAsync(b.vals + i, c.vals, m * sizeof(i64), cudaMemcpyHostToDevice, stream));
            CHECK(cudaEventRecord(c.copied, stream));
            if (copyMs) { CHECK(cudaEventSynchronize(c.copied)); *copyMs += msSince(t); }
        }
        CHECK(cudaEventRecord(b.copied, stream));
    }
};

struct Steps {
    double gather = 0, copy = 0, agg = 0, finish = 0, back = 0;
    double total() const { return gather + copy + agg + finish + back; }
};
using Factory = std::function<std::unique_ptr<Aggregator>()>;
struct HostResult { std::vector<u64> keys, cnt, sum; };

static Check checkResult(const Result& r) {
    DeviceBuffer<u64> dg, cs;
    dg.reserve(1);
    cs.reserve(3);
    CHECK(cudaMemcpy(dg.p, &r.groups, sizeof(u64), cudaMemcpyHostToDevice));
    return getCheck(r.keys, r.cnt, r.sum, dg.p, cs.p, gSms * 8);
}

static void copyBack(const Result& r, HostResult& h) {
    CHECK(cudaMemcpy(h.keys.data(), r.keys, r.groups * sizeof(u64), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h.cnt.data(), r.cnt, r.groups * sizeof(u64), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(h.sum.data(), r.sum, r.groups * sizeof(u64), cudaMemcpyDeviceToHost));
}

// One step after the other, each one timed
static Steps runSerial(const Factory& make, const HostData& d, u64 batch, Batch& b, Staging& staging, int threads, HostResult* back, Check* check) {
    Steps s;
    auto t = Clock::now();
    auto lap = [&](double& into) {
        CHECK(cudaDeviceSynchronize());
        into += msSince(t);
        t = Clock::now();
    };
    auto agg = make();
    lap(s.agg);
    for (u64 i = 0; i < d.n; i += batch) {
        u64 n = std::min(batch, d.n - i);
        staging.load(d, i, n, b, threads, 0, &s.gather, &s.copy);
        t = Clock::now();
        agg->add(b.keys, b.vals, n);
        lap(s.agg);
    }
    Result r = agg->finish();
    lap(s.finish);
    if (back) { copyBack(r, *back); lap(s.back); }
    if (check) *check = checkResult(r);
    return s;
}

// Gathering a batch, copying the one before and aggregating the one before that all overlap
static double runPipelined(const Factory& make, const HostData& d, u64 batch, Batches& slots, Staging& staging, int threads, HostResult& back) {
    std::mutex m;
    std::condition_variable cv;
    u64 produced = 0, consumed = 0, total = (d.n + batch - 1) / batch;
    auto start = Clock::now();
    std::thread producer([&] {
        CHECK(cudaSetDevice(0));
        cudaStream_t stream;
        CHECK(cudaStreamCreate(&stream));
        for (u64 j = 0; j < total; j++) {
            { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return produced - consumed < slots.size(); }); }
            u64 i = j * batch, n = std::min(batch, d.n - i);
            staging.load(d, i, n, *slots[j % slots.size()], threads, stream, nullptr, nullptr);
            { std::lock_guard<std::mutex> l(m); produced++; }
            cv.notify_all();
        }
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaStreamDestroy(stream));
    });
    auto agg = make();
    for (u64 j = 0; j < total; j++) {
        { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return produced > j; }); }
        Batch& b = *slots[j % slots.size()];
        CHECK(cudaEventSynchronize(b.copied));
        agg->add(b.keys, b.vals, std::min(batch, d.n - j * batch));
        CHECK(cudaStreamSynchronize(0));   // the buffer is about to be overwritten
        { std::lock_guard<std::mutex> l(m); consumed++; }
        cv.notify_all();
    }
    producer.join();
    Result r = agg->finish();
    copyBack(r, back);
    CHECK(cudaDeviceSynchronize());
    return msSince(start);
}

// How fast can pages get to the GPU?
static void copyBenchmark(const HostData& d, const std::vector<u64>& batches, Staging& staging, int threads) {
    printf("Copying %llu rows (%.1f GB, in pages of %llu rows) to the GPU; ns per row and GB/s\n", d.n, d.n * 16 / 1e9, d.page);
    printf("  %10s | %-17s | %-17s | %-17s | %-17s | %-17s | %-17s\n", "batch rows", "direct, pageable", "gather, 1 thread",
           ("gather, " + std::to_string(threads) + " thr").c_str(), "pinned copy", "copy time on GPU", "staged, all steps");
    for (u64 batch : batches) {
        Batch b(batch);
        u64* hKeys;
        i64* hVals;
        CHECK(cudaHostAlloc(&hKeys, batch * sizeof(u64), cudaHostAllocDefault));
        CHECK(cudaHostAlloc(&hVals, batch * sizeof(i64), cudaHostAllocDefault));
        auto best = [&](auto&& f) {
            double ms = 1e30;
            for (int r = 0; r < 3; r++) {
                auto t = Clock::now();
                for (u64 i = 0; i < d.n; i += batch) f(i, std::min(batch, d.n - i));
                CHECK(cudaDeviceSynchronize());
                ms = std::min(ms, msSince(t));
            }
            return ms;
        };
        auto pinnedCopy = [&](u64, u64 n) {
            CHECK(cudaMemcpyAsync(b.keys, hKeys, n * sizeof(u64), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpyAsync(b.vals, hVals, n * sizeof(i64), cudaMemcpyHostToDevice));
            CHECK(cudaDeviceSynchronize());
        };
        double direct = best([&](u64 i, u64 n) {
            CHECK(cudaMemcpy(b.keys, d.keys.data() + i, n * sizeof(u64), cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(b.vals, d.vals.data() + i, n * sizeof(i64), cudaMemcpyHostToDevice));
        });
        double g1 = best([&](u64 i, u64 n) { gatherPages(d, i, n, hKeys, hVals, 1); });
        double gt = best([&](u64 i, u64 n) { gatherPages(d, i, n, hKeys, hVals, threads); });
        double pinned = best(pinnedCopy);
        double engine = profiled([&] { for (u64 i = 0; i < d.n; i += batch) pinnedCopy(i, std::min(batch, d.n - i)); }).h2dMs;
        double staged = best([&](u64 i, u64 n) { staging.load(d, i, n, b, threads, 0, nullptr, nullptr); CHECK(cudaEventSynchronize(b.copied)); });
        CHECK(cudaFreeHost(hKeys));
        CHECK(cudaFreeHost(hVals));
        printf("  %10llu", batch);
        for (double ms : {direct, g1, gt, pinned, engine, staged}) printf(" | %7.3f %7.1f  ", ms * 1e6 / d.n, d.n * 16 / (ms * 1e6));
        printf("\n");
    }
    printf("\n");
}

// ===========================================================================
static std::vector<std::string> split(const std::string& s) {
    std::vector<std::string> out;
    for (size_t i = 0; i <= s.size();) {
        size_t e = std::min(s.find(',', i), s.size());
        if (e > i) out.push_back(s.substr(i, e - i));
        i = e + 1;
    }
    return out;
}
static std::vector<u64> numbers(const std::string& s) {
    std::vector<u64> out;
    for (auto& x : split(s)) out.push_back((u64)atof(x.c_str()));
    return out;
}

static int run(int argc, char** argv) {
    std::string optRows = "100e6", optSkew = "1", optPage = "8192", optBatches = "16777216", optKeys = "16,1e3,1e5,1e6,1e7,5e7";
    std::string optAlgos = "group-ids,basic,aos,smem,part,sort,stream16,stream128", optSms, optThreads = "4", optReps = "2", optCsv, optCopy = "0", optKernels = "0", optOp = "agg";
#ifdef WITH_CUDF
    optAlgos += ",cudf merge,cudf stream";
#endif
    std::map<std::string, std::string*> opts = {
        {"--rows", &optRows}, {"--skew", &optSkew}, {"--page", &optPage}, {"--batches", &optBatches}, {"--keys", &optKeys},
        {"--algos", &optAlgos}, {"--sms", &optSms}, {"--gather-threads", &optThreads}, {"--reps", &optReps}, {"--csv", &optCsv},
        {"--copy", &optCopy}, {"--kernels", &optKernels}, {"--op", &optOp}};
    for (int i = 1; i < argc; i += 2) {
        auto it = opts.find(argv[i]);
        if (it == opts.end() || i + 1 >= argc) {
            fprintf(stderr, "usage: %s [option value]...\noptions:", argv[0]);
            for (auto& o : opts) fprintf(stderr, " %s (%s)", o.first.c_str(), o.second->c_str());
            fprintf(stderr, "\n");
            return 1;
        }
        *it->second = argv[i + 1];
    }
    gIdsOnly = optOp == "ids";
    if (!gIdsOnly && optOp != "agg") { fprintf(stderr, "--op must be agg or ids\n"); return 1; }
    if (gIdsOnly) for (auto& a : split(optAlgos)) if (a != "group-ids" && a != "cpu") {
        fprintf(stderr, "--op ids: only for --algos group-ids,cpu\n");
        return 1;
    }
    HostData d;
    d.n = (u64)atof(optRows.c_str());
    d.page = (u64)atof(optPage.c_str());
    int skew = std::max(1, atoi(optSkew.c_str())), threads = atoi(optThreads.c_str()), reps = std::max(1, atoi(optReps.c_str()));
    std::vector<u64> batches = numbers(optBatches), sms = numbers(optSms);
    if (!d.n || d.n >= (1ULL << 31) || !d.page || batches.empty()) { fprintf(stderr, "invalid sizes\n"); return 1; }
    for (u64& b : batches) {   // whole pages
        b = std::max<u64>(1, b / d.page) * d.page;
        if (b >= (1ULL << 30)) { fprintf(stderr, "batch too large\n"); return 1; }
    }

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    gSms = prop.multiProcessorCount;
    printf("GPU: %s, %d cores (SMs) | %llu rows in pages of %llu | skew %d | %d gather threads\n\n", prop.name, gSms, d.n, d.page, skew, threads);
    d.keys.resize(d.n);
    d.vals.resize(d.n);
    FILE* csv = optCsv.empty() ? nullptr : fopen(optCsv.c_str(), "a");
    bool allOk = true;
    Staging staging;

    if (atoi(optCopy.c_str())) copyBenchmark(d, batches, staging, threads);

    for (u64 K : numbers(optKeys)) {
        if (K > d.n) continue;
        Check ref;
        {   // generate on the GPU, compute the expected result in one go, move the data to the CPU
            DeviceBuffer<u64> k;
            DeviceBuffer<i64> v;
            k.reserve(d.n);
            v.reserve(d.n);
            genData<<<gSms * 8, BLOCK>>>(k.p, v.p, d.n, K, skew);
            CHECK(cudaMemcpy(d.keys.data(), k.p, d.n * sizeof(u64), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(d.vals.data(), v.p, d.n * sizeof(i64), cudaMemcpyDeviceToHost));
            SortAgg sort;
            sort.add(k.p, v.p, d.n);
            Result r = sort.finish();
            if (gIdsOnly) {   // the accumulators stay 0; the keys are still checked
                CHECK(cudaMemset((void*)r.cnt, 0, r.groups * sizeof(u64)));
                CHECK(cudaMemset((void*)r.sum, 0, r.groups * sizeof(u64)));
            }
            ref = checkResult(r);
        }
        if (!gIdsOnly && ref.rows != d.n) { fprintf(stderr, "the reference result is wrong\n"); return 1; }
        devicePool.trim();
        HostResult back;
        for (auto* x : {&back.keys, &back.cnt, &back.sum}) x->resize(ref.groups);
        size_t freeBytes, totalBytes;
        CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
        printf("K = %llu possible keys -> %llu groups   (checksums %016llx %016llx)   %.1f GB of GPU memory free\n",
               K, ref.groups, ref.cs1, ref.cs2, freeBytes * 1e-9);
        printf("  %-11s %9s | %7s %7s %8s %7s %7s %9s | %9s %8s | %8s %9s %6s %8s %7s\n", "algorithm", "batch", "gather", "copy", "agg",
               "finish", "back", "total ms", "pipelined", "ns/row", "GPU busy", "core-ms", "cores", "kernels", "peak GB");

        for (u64 batch : batches) {
            Batches slots;
            for (int i = 0; i < PIPELINE_DEPTH; i++) slots.push_back(std::make_unique<Batch>(batch));
            for (const std::string& name : split(optAlgos)) {
                Factory make;
                bool cudfAlgo = name.rfind("cudf", 0) == 0;
                if (name == "group-ids")      make = [] { return std::make_unique<GroupIdsAgg>(); };
                else if (name == "basic")     make = [] { return std::make_unique<HashAgg<SoaStore, Insert::Rows>>(); };
                else if (name == "aos")       make = [] { return std::make_unique<HashAgg<AosStore, Insert::Warp>>(); };
                else if (name == "smem")      make = [] { return std::make_unique<HashAgg<AosStore, Insert::Smem>>(); };
                else if (name == "part")      make = [] { return std::make_unique<HashAgg<AosStore, Insert::Part>>(); };
                else if (name == "sort")      make = [] { return std::make_unique<SortAgg>(); };
                else if (name == "stream16")  make = [] { return std::make_unique<StreamAdapter>(16000000); };
                else if (name == "stream128") make = [] { return std::make_unique<StreamAdapter>(128000000); };
#ifdef WITH_CUDF
                else if (name == "cudf merge")  make = [] { return std::make_unique<CudfMergeAgg>(); };
                else if (name == "cudf stream") make = [&] { return std::make_unique<CudfStreamAgg>(std::max(K, batch)); };
#endif
                else if (name == "cpu") {
                    auto t = Clock::now();
                    CpuAgg agg;
                    for (u64 i = 0; i < d.n; i += d.page) agg.add(d.keys.data() + i, d.vals.data() + i, std::min(d.page, d.n - i));
                    Result r = agg.finish();
                    double ms = msSince(t);
                    u64 a = 0, b = 0, c = 0;
                    for (u64 g = 0; g < r.groups; g++) { a += r.keys[g] * r.cnt[g]; b += r.keys[g] ^ r.sum[g]; c += r.cnt[g]; }
                    bool ok = r.groups == ref.groups && a == ref.cs1 && b == ref.cs2 && c == ref.rows;
                    allOk &= ok;
                    printf("  %-11s %9llu | %7s %7s %8.1f %7s %7s %9.1f | %9s %8.3f | %s\n", "cpu", d.page, "-", "-", ms, "-", "-", ms, "-", ms * 1e6 / d.n, ok ? "" : "WRONG");
                    if (csv) fprintf(csv, "%d,%llu,cpu,%llu,0,0,0,%.3f,0,0,%.3f,0,0,0,0,%d,0\n", skew, K, d.page, ms, ms, ok);
                    continue;
                }
                else { fprintf(stderr, "unknown algorithm %s\n", name.c_str()); return 1; }

                devicePool.trim();
                devicePool.peak = devicePool.used;
                // Too little memory does not fail under WSL, it just makes everything extremely slow
                CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));
                if (freeBytes < totalBytes / 10 * 7) {
                    fprintf(stderr, "only %.1f GB of GPU memory free, timings would be wrong. After \"cudf stream\" memory\n"
                                    "stays occupied until the process ends: use one key count and batch size per process\n"
                                    "(run_incremental.sh does)\n", freeBytes * 1e-9);
                    return 1;
                }
#ifdef WITH_CUDF
                std::unique_ptr<rmm::mr::pool_memory_resource> rmmPool;
                if (cudfAlgo) {   // its memory is not measured
                    rmmPool = std::make_unique<rmm::mr::pool_memory_resource>(rmm::mr::cuda_memory_resource{}, rmm::percent_of_free_device_memory(85));
                    cudf::set_current_device_resource(*rmmPool);
                }
#endif
                auto line = [&](int cores, const Steps& s, double piped, const Profile& p, bool ok) {
                    allOk &= ok;
                    double busy = p.kernelMs + p.memsetMs, core = p.coreMs + p.memsetMs * cores;
                    printf("  %-11s %9llu | %7.1f %7.1f %8.1f %7.1f %7.1f %9.1f |", name.c_str(), batch, s.gather, s.copy, s.agg, s.finish, s.back, s.total());
                    if (piped > 0) printf(" %9.1f %8.3f |", piped, piped * 1e6 / d.n); else printf(" %9s %8.3f |", "-", (s.agg + s.finish) * 1e6 / d.n);
                    if (p.kernels) {
                        printf(" %8.1f %9.0f %6.1f %8llu", busy, core, core / busy, p.kernels);
                        if (cudfAlgo) printf(" %7s", "-"); else printf(" %7.2f", devicePool.peak * 1e-9);
                    } else printf(" %d cores", cores);
                    printf("%s\n", ok ? "" : "  WRONG");
                    fflush(stdout);
                    if (csv) fprintf(csv, "%d,%llu,%s,%llu,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%d,%.3f\n", skew, K, name.c_str(), batch, cores,
                                     s.gather, s.copy, s.agg, s.finish, s.back, s.total(), piped, busy, core, p.kernels, ok, cudfAlgo ? 0.0 : devicePool.peak * 1e-9);
                };
                auto same = [&](const Check& c) { return c.groups == ref.groups && c.cs1 == ref.cs1 && c.cs2 == ref.cs2 && c.rows == ref.rows; };
                auto bestSerial = [&](Check& c) {
                    Steps best = runSerial(make, d, batch, *slots[0], staging, threads, &back, &c);   // also fills the memory pool
                    bool warmupOnly = true;
                    for (int r = 0; r < reps; r++) {
                        Steps s = runSerial(make, d, batch, *slots[0], staging, threads, &back, nullptr);
                        if (warmupOnly || s.agg + s.finish < best.agg + best.finish) best = s;
                        warmupOnly = false;
                    }
                    return best;
                };
                if (sms.empty()) {
                    Check c;
                    Steps s = bestSerial(c);
                    double piped = 1e30;
                    for (int r = 0; r < reps; r++) piped = std::min(piped, runPipelined(make, d, batch, slots, staging, threads, back));
                    u64 a = 0, b = 0, rows = 0;   // the pipelined result, from its copy in CPU memory
                    for (u64 g = 0; g < ref.groups; g++) { a += back.keys[g] * back.cnt[g]; b += back.keys[g] ^ back.sum[g]; rows += back.cnt[g]; }
                    bool pipedOk = a == ref.cs1 && b == ref.cs2 && rows == ref.rows;
                    Profile p;   // the better of two runs, so that a hiccup does not end up in the results
                    for (int r = 0; r < 2; r++) {
                        Profile q = profiled([&] { runSerial(make, d, batch, *slots[0], staging, threads, nullptr, nullptr); });
                        if (r == 0 || q.kernelMs < p.kernelMs) p = q;
                    }
                    line(gSms, s, piped, p, same(c) && pipedOk);
                    if (atoi(optKernels.c_str())) {   // where the GPU time went; c++filt makes the names readable
                        std::vector<std::pair<double, std::string>> top;
                        for (auto& e : p.byKernel) top.push_back({e.second.first, e.first});
                        std::sort(top.rbegin(), top.rend());
                        for (size_t i = 0; i < top.size() && i < 6; i++)
                            printf("      %8.2f ms %6llux  %s\n", top[i].first, p.byKernel[top[i].second].second, top[i].second.c_str());
                    }
                } else {
                    for (u64 cores : sms) {
                        auto f = [&] { Check c; Steps s = bestSerial(c); line(gSms, s, 0, Profile(), same(c)); };
                        if ((int)cores >= gSms) f(); else withCores((int)cores, f);
                    }
                }
#ifdef WITH_CUDF
                if (cudfAlgo) cudf::reset_current_device_resource();
#endif
            }
        }
        printf("\n");
    }
    devicePool.trim();
    if (csv) fclose(csv);
    printf(allOk ? "All results correct\n" : "SOME RESULTS ARE WRONG\n");
    return allOk ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {   // libcudf and RMM report errors by throwing
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
