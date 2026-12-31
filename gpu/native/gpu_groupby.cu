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
// C interface to StreamAgg, called from Java (io.trino.operator.gpu.GpuLibrary)
// through the foreign function API:
//
//     SELECT key, count(*), count(value), sum(value) GROUP BY key      -- bigint
//
// Rows arrive in chunks. A chunk has pinned CPU buffers, which many Java threads fill, and GPU
// buffers. While one chunk is aggregated the next one is being copied.
//
// Instead of rows, an aggregation can take partial results of other aggregations ("merging"):
// (key, count(*), count(value), sum(value)), e.g. from the GPUs of other nodes.
//
// Threads: gpu_agg_* except read only from one thread, which all aggregations of the process share.
// The rest from any thread. All functions return 0 or an error code; gpu_error() has the message.
//
// NULL keys are handled by the caller. NULL values are marked in the chunk's valid bytes.
//
// Sums are exact: StreamAgg's 64-bit sums can wrap around, so the sum of |value| over all rows is
// tracked, which bounds every group's sum. That is enough while it stays below 2^63 and there are
// no NULLs ("fast"). Otherwise the aggregation becomes "wide", with a second StreamAgg:
//
//     low:  all rows, value (NULL as 0)       -> count(*),     sum mod 2^64
//     high: rows with a value, value >> 32    -> count(value), sum of the high halves
//
// From both the exact sum follows (finalizeWide). Groups from before the switch are kept in `early`.

#include <cstdio>
#include <stdexcept>
#include <string>

#define CHECK(call)                                                                                       \
    do {                                                                                                  \
        cudaError_t err_ = (call);                                                                        \
        if (err_ != cudaSuccess)                                                                          \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) + " at line " + std::to_string(__LINE__)); \
    } while (0)
#define FATAL(message) throw std::runtime_error(message)
#include "groupby_common.cuh"

#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#include <algorithm>

namespace {

enum Status { OK = 0, FAILED = 1, SUM_OVERFLOW = 2 };
thread_local std::string lastError;

template <class F>
int guarded(F&& f) {
    try { return f(); }
    catch (const std::exception& e) {
        lastError = e.what();
        cudaGetLastError();   // resets it: CUB would report it again in the next aggregation
        return FAILED;
    }
}

int sms() {
    static int n = [] {
        cudaDeviceProp prop;
        CHECK(cudaGetDeviceProperties(&prop, 0));
        devicePool.mustStayFree = 600ULL << 20;
        return prop.multiProcessorCount;
    }();
    return n;
}

// Not a blocking stream: those wait for everything on the default stream, i.e. for the aggregation
cudaStream_t newStream() {
    cudaStream_t s;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    return s;
}
std::mutex copyLock;
cudaStream_t copyStream() { static cudaStream_t s = newStream(); return s; }

struct Chunk {
    u64 rows;
    u64 *hostKeys = nullptr, *keys = nullptr;
    i64 *hostVals = nullptr, *vals = nullptr;
    unsigned char *hostValid = nullptr, *valid = nullptr;   // hostValid is all 1 between uses
    // Only for merging. valueCounts is only used if a chunk has nulls, i.e. it differs from counts
    u64 *hostCounts = nullptr, *counts = nullptr, *hostValueCounts = nullptr, *valueCounts = nullptr;
    cudaEvent_t copied = nullptr;
};

struct ResultBuffer { u64* p; cudaStream_t stream; };

void load(Chunk& c, u64 rows, bool values, bool nulls, bool merging) {
    std::lock_guard<std::mutex> l(copyLock);
    CHECK(cudaMemcpyAsync(c.keys, c.hostKeys, rows * sizeof(u64), cudaMemcpyHostToDevice, copyStream()));
    if (values) CHECK(cudaMemcpyAsync(c.vals, c.hostVals, rows * sizeof(i64), cudaMemcpyHostToDevice, copyStream()));
    if (merging) CHECK(cudaMemcpyAsync(c.counts, c.hostCounts, rows * sizeof(u64), cudaMemcpyHostToDevice, copyStream()));
    if (merging && nulls) CHECK(cudaMemcpyAsync(c.valueCounts, c.hostValueCounts, rows * sizeof(u64), cudaMemcpyHostToDevice, copyStream()));
    if (!merging && nulls) CHECK(cudaMemcpyAsync(c.valid, c.hostValid, rows, cudaMemcpyHostToDevice, copyStream()));
    CHECK(cudaEventRecord(c.copied, copyStream()));
}

// ---------------------------------------------------------------------------
struct ChunkStats { u64 emptyKeys; double absSum; };

// StreamAgg marks free slots with the key EMPTY (-1), which is a valid bigint
__global__ void chunkStats(const u64* __restrict__ keys, const i64* __restrict__ vals, u64 n, ChunkStats* stats) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    double sum = 0;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) {
        if (keys[r] == EMPTY) atomicAdd(&stats->emptyKeys, 1ULL);
        if (vals) sum += fabs((double)vals[r]);
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_down_sync(~0u, sum, offset) * (threadIdx.x % 32 + offset < 32);
    if (threadIdx.x % 32 == 0 && sum != 0) atomicAdd(&stats->absSum, sum);
}

// Rows with a value: (key, value >> 32), in any order
__global__ void highHalves(const u64* __restrict__ keys, const i64* __restrict__ vals, const unsigned char* __restrict__ valid,
                           u64 n, u64* outKeys, i64* outVals, u64* count) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) {
        if (valid && !valid[r]) continue;
        u64 to = valid ? atomicAdd(count, 1ULL) : r;
        outKeys[to] = keys[r];
        outVals[to] = vals[r] >> 32;
    }
}

// The same for partial results; those without values are left out. Without valueCounts: counts
__global__ void highPartials(const u64* __restrict__ keys, const i64* __restrict__ sums, const u64* __restrict__ valueCounts,
                             u64 n, u64* outKeys, u64* outCounts, i64* outSums, u64* count) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 r = (u64)blockIdx.x * blockDim.x + threadIdx.x; r < n; r += stride) {
        if (!valueCounts[r]) continue;
        u64 to = atomicAdd(count, 1ULL);
        outKeys[to] = keys[r];
        outCounts[to] = valueCounts[r];
        outSums[to] = sums[r] >> 32;
    }
}

struct Wide { u64 rows, values, low; i64 high; };
struct WidePlus {
    __host__ __device__ __forceinline__ Wide operator()(const Wide& a, const Wide& b) const {
        return {a.rows + b.rows, a.values + b.values, a.low + b.low, a.high + b.high};
    }
};
struct GroupsView { const u64 *cnt, *sum; u64 n; };
// Entry i of early ++ low ++ high
struct ToWide {
    GroupsView early, low, high;
    __host__ __device__ __forceinline__ Wide operator()(unsigned i) const {
        if (i < early.n) return {early.cnt[i], early.cnt[i], early.sum[i], (i64)early.sum[i] >> 32};
        i -= (unsigned)early.n;
        if (i < low.n) return {low.cnt[i], 0, low.sum[i], 0};
        i -= (unsigned)low.n;
        return {0, high.cnt[i], 0, (i64)high.sum[i]};
    }
};
__global__ void iota(unsigned* p, u64 n) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) p[i] = (unsigned)i;
}

// The exact sum is high * 2^32 + rest, where rest is the sum of the values' low 32 bits. rest is
// below 2^64 for less than 2^32 values, so it is known exactly although `low` may have wrapped.
// When merging, that limit is on the number of partial results, not of values.
__host__ __device__ __forceinline__ bool overflows(const Wide& w, bool merging) {
    if (!w.values) return false;
    if (!merging && w.values >> 32) return true;
    u64 rest = w.low - ((u64)w.high << 32);
    i64 top = w.high + (i64)(rest >> 32);
    return top < -(1LL << 31) || top >= (1LL << 31);
}
__global__ void finalizeWide(const Wide* __restrict__ w, u64 n, bool merging, u64* rows, u64* values, u64* sum, u64* overflow) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        rows[i] = w[i].rows;
        values[i] = w[i].values;
        sum[i] = w[i].low;
        if (overflows(w[i], merging)) atomicOr(overflow, 1ULL);
    }
}

struct Groups {
    DeviceBuffer<u64> keys, cnt, sum;
    u64 n = 0;
    GroupsView view() const { return {cnt.p, sum.p, n}; }
};

class Aggregation {
    u64 bufferRows;
    bool hasValues, merging, wide = false;
    double absSum = 0;
    std::unique_ptr<StreamAgg> low, high;
    u64 lowRows = 0, highRows = 0;
    Groups early;
    DeviceBuffer<ChunkStats> dStats;
    DeviceBuffer<u64> counter, highKeys, highCounts;
    DeviceBuffer<i64> highVals, zeros;
    Wide emptyKey{0, 0, 0, 0};
    // The result: groups.cnt = count(*), values = count(value) if it can differ
    Groups groups;
    DeviceBuffer<u64> values;

    // Takes the groups out of an aggregation and deletes it
    Groups finishOne(std::unique_ptr<StreamAgg>& agg, u64& rows) {
        Groups g;
        if (rows) {
            u64 cap = std::min<u64>(rows, 1ULL << 20);
            while (true) {
                g.keys.reserve(cap + 1); g.cnt.reserve(cap + 1); g.sum.reserve(cap + 1);   // + 1: room for the key EMPTY
                g.n = agg->finish(Output{g.keys.p, g.cnt.p, g.sum.p, counter.p}, cap);
                if (g.n <= cap) break;
                cap = g.n;
            }
            CHECK(cudaStreamSynchronize(0));
        }
        agg.reset();
        rows = 0;
        return g;
    }

    void becomeWide() {
        early = finishOne(low, lowRows);
        low = std::make_unique<StreamAgg>(sms(), bufferRows);
        high = std::make_unique<StreamAgg>(sms(), bufferRows);
        wide = true;
    }

    u64 mergeWide() {
        Groups l = finishOne(low, lowRows), h = finishOne(high, highRows);
        u64 n = early.n + l.n + h.n, most = early.n + l.n;
        if (n >= (1ULL << 31)) FATAL("too many groups for the GPU");
        if (!n) return OK;
        DeviceBuffer<u64> keys[2], unique;
        DeviceBuffer<unsigned> index[2];
        DeviceBuffer<Wide> merged;
        DeviceBuffer<char> temp;
        DeviceBuffer<int> numRuns;
        for (int i = 0; i < 2; i++) { keys[i].reserve(n); index[i].reserve(n); }
        u64 at = 0;
        for (Groups* g : {&early, &l, &h}) {
            if (g->n) CHECK(cudaMemcpyAsync(keys[0].p + at, g->keys.p, g->n * sizeof(u64), cudaMemcpyDeviceToDevice));
            at += g->n;
            g->keys = DeviceBuffer<u64>();
        }
        iota<<<sms() * 8, BLOCK>>>(index[0].p, n);
        cub::DoubleBuffer<u64> dk(keys[0].p, keys[1].p);
        cub::DoubleBuffer<unsigned> di(index[0].p, index[1].p);
        size_t bytes = 0;
        CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, dk, di, (int)n));
        temp.reserve(bytes);
        CHECK(cub::DeviceRadixSort::SortPairs(temp.p, bytes, dk, di, (int)n));

        unique.reserve(most + 1);
        merged.reserve(most);
        numRuns.reserve(1);
        auto entries = cuda::make_transform_iterator((const unsigned*)di.Current(), ToWide{early.view(), l.view(), h.view()});
        bytes = 0;
        CHECK(cub::DeviceReduce::ReduceByKey(nullptr, bytes, dk.Current(), unique.p, entries, merged.p, numRuns.p, WidePlus{}, (int)n));
        temp.reserve(bytes);
        CHECK(cub::DeviceReduce::ReduceByKey(temp.p, bytes, dk.Current(), unique.p, entries, merged.p, numRuns.p, WidePlus{}, (int)n));
        int g;
        CHECK(cudaMemcpy(&g, numRuns.p, sizeof(g), cudaMemcpyDeviceToHost));

        for (int i = 0; i < 2; i++) { keys[i] = DeviceBuffer<u64>(); index[i] = DeviceBuffer<unsigned>(); }
        early = Groups(); l = Groups(); h = Groups();
        groups.n = (u64)g;
        groups.keys = std::move(unique);
        groups.cnt.reserve(most + 1); groups.sum.reserve(most + 1); values.reserve(most + 1);
        CHECK(cudaMemsetAsync(counter.p, 0, sizeof(u64)));
        finalizeWide<<<sms() * 8, BLOCK>>>(merged.p, groups.n, merging, groups.cnt.p, values.p, groups.sum.p, counter.p);
        u64 overflow;
        CHECK(cudaMemcpy(&overflow, counter.p, sizeof(u64), cudaMemcpyDeviceToHost));
        return overflow ? SUM_OVERFLOW : OK;
    }

    static void put(DeviceBuffer<u64>& b, u64 i, u64 v) { CHECK(cudaMemcpy(b.p + i, &v, sizeof(u64), cudaMemcpyHostToDevice)); }

public:
    Aggregation(u64 bufferRows, bool hasValues, bool merging) : bufferRows(bufferRows), hasValues(hasValues), merging(merging) {
        low = std::make_unique<StreamAgg>(sms(), bufferRows);
        dStats.reserve(1);
        counter.reserve(1);
    }

    // Frees everything. Only gpu_agg_close may be called afterwards
    void drop() {
        dropped = true;
        low.reset(); high.reset();
        early = Groups(); groups = Groups();
        for (auto* b : {&highKeys, &highCounts, &values}) *b = DeviceBuffer<u64>();
        for (auto* b : {&highVals, &zeros}) *b = DeviceBuffer<i64>();
    }
    bool dropped = false;

    void add(Chunk& c, u64 rows, bool nulls) {
        CHECK(cudaEventSynchronize(c.copied));
        const i64* vals = c.vals;
        if (!hasValues && zeros.cap < rows) {
            zeros.reserve(c.rows);
            CHECK(cudaMemsetAsync(zeros.p, 0, zeros.cap * sizeof(i64)));
        }
        if (!hasValues) vals = zeros.p;

        CHECK(cudaMemsetAsync(dStats.p, 0, sizeof(ChunkStats)));
        chunkStats<<<sms() * 8, BLOCK>>>(c.keys, hasValues ? c.vals : nullptr, rows, dStats.p);
        ChunkStats stats;
        CHECK(cudaMemcpy(&stats, dStats.p, sizeof(stats), cudaMemcpyDeviceToHost));

        if (stats.emptyKeys) {   // rare: take these rows out on the CPU and copy the chunk again
            u64 n = 0;
            for (u64 r = 0; r < rows; r++) {
                bool valid = merging || !nulls || c.hostValid[r];
                i64 v = hasValues ? c.hostVals[r] : 0;
                u64 count = merging ? c.hostCounts[r] : 1;
                u64 values = !valid ? 0 : merging && nulls ? c.hostValueCounts[r] : count;
                if (c.hostKeys[r] == EMPTY) {
                    emptyKey = WidePlus{}(emptyKey, values ? Wide{count, values, (u64)v, v >> 32} : Wide{count, 0, 0, 0});
                    continue;
                }
                if (merging) c.hostCounts[n] = count;
                if (merging && nulls) c.hostValueCounts[n] = values;
                c.hostKeys[n] = c.hostKeys[r];
                if (hasValues) c.hostVals[n] = v;
                if (!merging && nulls) c.hostValid[n] = valid;
                n++;
            }
            if (!merging && nulls) memset(c.hostValid + n, 1, rows - n);
            rows = n;
            if (rows) load(c, rows, hasValues, nulls, merging);
            CHECK(cudaEventSynchronize(c.copied));
        }
        if (!merging && nulls) memset(c.hostValid, 1, rows);
        if (!rows) return;

        absSum += stats.absSum;
        if (!wide && (nulls || absSum > 9.2e18)) becomeWide();   // 2^63 = 9.223e18; the rounding error is far smaller
        if (merging) low->addPartials(c.keys, c.counts, vals, rows);
        else low->addPage(c.keys, vals, rows);
        lowRows += rows;
        if (wide) {
            highKeys.reserve(c.rows);
            highVals.reserve(c.rows);
            CHECK(cudaMemsetAsync(counter.p, 0, sizeof(u64)));
            u64 n = rows;
            if (merging) {
                highCounts.reserve(c.rows);
                highPartials<<<sms() * 8, BLOCK>>>(c.keys, vals, nulls ? c.valueCounts : c.counts, rows, highKeys.p, highCounts.p, highVals.p, counter.p);
            }
            else highHalves<<<sms() * 8, BLOCK>>>(c.keys, vals, nulls ? c.valid : nullptr, rows, highKeys.p, highVals.p, counter.p);
            if (merging || nulls) CHECK(cudaMemcpy(&n, counter.p, sizeof(u64), cudaMemcpyDeviceToHost));
            if (n && merging) high->addPartials(highKeys.p, highCounts.p, highVals.p, n);
            else if (n) high->addPage(highKeys.p, highVals.p, n);
            highRows += n;
        }
        CHECK(cudaStreamSynchronize(0));   // the chunk is about to be filled again
        CHECK(cudaGetLastError());         // failed kernel launches
    }

    // Upper bounds for the memory that add() and finish() allocate. Not included: a change to `wide` because of large sums
    static u64 padded(u64 bytes) { return bytes ? bytes + bytes / 4 + (4 << 20) : 0; }   // DevicePool can hand out more than asked for
    static u64 needForOpen(u64 chunkRows) { return padded(StreamAgg::needForOpen() + chunkRows * sizeof(i64)); }
    u64 needForAdd(const Chunk& c, u64 rows, bool nulls) const {
        u64 need = !hasValues && zeros.cap < rows ? c.rows * sizeof(i64) : 0;
        if (!wide && nulls) need += needForGroups(*low, lowRows) + 2 * StreamAgg::needForOpen() + 24 * c.rows;
        else need += merging ? low->needForPartials(rows) : low->needForPage(rows);
        if (wide) need += (highKeys.cap ? 0 : 24 * c.rows) + (merging ? high->needForPartials(rows) : high->needForPage(rows));
        return padded(need);
    }
    u64 needForFinish() const {
        if (!wide) return padded(needForGroups(*low, lowRows));
        // finish() goes through these phases. What a phase has freed is available to the next one
        u64 l = lowRows ? low->maxGroups() : 0, h = highRows ? high->maxGroups() : 0;
        u64 most = early.n + l, n = most + h;
        i64 finishLow = needForGroups(*low, lowRows);
        i64 finishHigh = (i64)(24 * l + needForGroups(*high, highRows)) - (i64)low->held();
        i64 inputs = (i64)(24 * (l + h)) - (i64)low->held() - (i64)high->held();
        i64 sort = inputs + 24 * n;
        i64 reduce = sort - 8 * n + 40 * most;               // the keys of the inputs are freed before
        i64 results = reduce - 16 * n - 24 * n + 24 * most;   // as well as the sorted entries and all inputs
        i64 need = std::max({finishLow, finishHigh, sort, reduce, results, (i64)0});
        return padded((u64)need + n / 8 + (64ULL << 20));
    }
private:
    static u64 needForGroups(const StreamAgg& agg, u64 rows) { return rows ? agg.needForFinish() + (24ULL << 20) : 0; }
public:

    // How far aggregating has reduced the rows, as far as known
    void reduction(u64* rows, u64* groups) const {
        *rows = low->rowsMerged();
        *groups = low->groupsMerged();
    }

    int finish(u64* outGroups, int* outWide) {
        if (wide) {
            int status = (int)mergeWide();
            if (status != OK) return status;
        }
        else groups = finishOne(low, lowRows);
        if (emptyKey.rows) {
            if (overflows(emptyKey, merging)) return SUM_OVERFLOW;
            if (emptyKey.values != emptyKey.rows && !wide) {   // count(value) is needed for this group only
                values.reserve(groups.n + 1);
                if (groups.n) CHECK(cudaMemcpyAsync(values.p, groups.cnt.p, groups.n * sizeof(u64), cudaMemcpyDeviceToDevice));
                wide = true;
            }
            for (auto* b : {&groups.keys, &groups.cnt, &groups.sum}) b->reserve(1);   // if there are no other groups
            if (wide) values.reserve(1);
            put(groups.keys, groups.n, EMPTY);
            put(groups.cnt, groups.n, emptyKey.rows);
            put(groups.sum, groups.n, emptyKey.low);
            if (wide) put(values, groups.n, emptyKey.values);
            groups.n++;
        }
        highKeys = DeviceBuffer<u64>(); highCounts = DeviceBuffer<u64>(); highVals = DeviceBuffer<i64>(); zeros = DeviceBuffer<i64>();
        CHECK(cudaStreamSynchronize(0));
        CHECK(cudaGetLastError());
        *outGroups = groups.n;
        *outWide = wide;
        return OK;
    }

    // n keys, n count(*), n sums and, if wide, n count(value)
    void read(ResultBuffer& b, u64 from, u64 n) const {
        const DeviceBuffer<u64>* columns[] = {&groups.keys, &groups.cnt, &groups.sum, &values};
        for (int i = 0; i < (wide ? 4 : 3); i++)
            CHECK(cudaMemcpyAsync(b.p + i * n, columns[i]->p + from, n * sizeof(u64), cudaMemcpyDeviceToHost, b.stream));
        CHECK(cudaStreamSynchronize(b.stream));
    }
};
}

#pragma GCC visibility push(default)
extern "C" {

const char* gpu_error() { return lastError.c_str(); }

int gpu_chunk_open(u64 rows, void** out) {
    return guarded([&] {
        auto* c = new Chunk;
        c->rows = rows;
        CHECK(cudaHostAlloc(&c->hostKeys, rows * sizeof(u64), cudaHostAllocDefault));
        CHECK(cudaHostAlloc(&c->hostVals, rows * sizeof(i64), cudaHostAllocDefault));
        CHECK(cudaHostAlloc(&c->hostValid, rows, cudaHostAllocDefault));
        memset(c->hostValid, 1, rows);
        CHECK(cudaMalloc(&c->keys, rows * sizeof(u64)));
        CHECK(cudaMalloc(&c->vals, rows * sizeof(i64)));
        CHECK(cudaMalloc(&c->valid, rows));
        CHECK(cudaEventCreate(&c->copied));
        *out = c;
        return OK;
    });
}
void* gpu_chunk_keys(Chunk* c)   { return c->hostKeys; }
void* gpu_chunk_values(Chunk* c) { return c->hostVals; }
void* gpu_chunk_valid(Chunk* c)  { return c->hostValid; }

// The buffers for merging, allocated by the first call
int gpu_chunk_counts(Chunk* c, void** counts, void** valueCounts) {
    return guarded([&] {
        if (!c->hostCounts) CHECK(cudaHostAlloc(&c->hostCounts, c->rows * sizeof(u64), cudaHostAllocDefault));
        if (!c->hostValueCounts) CHECK(cudaHostAlloc(&c->hostValueCounts, c->rows * sizeof(u64), cudaHostAllocDefault));
        if (!c->counts) CHECK(cudaMalloc(&c->counts, c->rows * sizeof(u64)));
        if (!c->valueCounts) CHECK(cudaMalloc(&c->valueCounts, c->rows * sizeof(u64)));
        *counts = c->hostCounts;
        *valueCounts = c->hostValueCounts;
        return OK;
    });
}

// Starts copying a filled chunk and returns
int gpu_chunk_load(Chunk* c, u64 rows, int values, int nulls, int merging) {
    return guarded([&] { load(*c, rows, values, nulls, merging); return OK; });
}

int gpu_result_open(u64 rows, void** out, void** data) {
    return guarded([&] {
        auto* b = new ResultBuffer;
        CHECK(cudaHostAlloc(&b->p, rows * 4 * sizeof(u64), cudaHostAllocDefault));
        b->stream = newStream();
        *out = b;
        *data = b->p;
        return OK;
    });
}

// Bytes that all aggregations use, now and at most since the last call. Without the chunks. Only on the thread of gpu_agg_*
int gpu_memory(u64* used, u64* peak) {
    *used = devicePool.used;
    *peak = devicePool.peak;
    devicePool.peak = devicePool.used;
    return OK;
}

// Aggregations use at most this much together
int gpu_memory_limit(u64 bytes) { devicePool.limit = bytes; return OK; }

// If memory runs out, these aggregations are dropped, the first ones first. n = 0 ends that. They must not be in use
int gpu_agg_victims(Aggregation** victims, u64 n) {
    std::vector<Aggregation*> left(victims, victims + n);
    std::reverse(left.begin(), left.end());
    if (n) devicePool.reclaim = [left]() mutable {
        if (left.empty()) return false;
        left.back()->drop();
        left.pop_back();
        return true;
    };
    else devicePool.reclaim = nullptr;
    return OK;
}
int gpu_agg_dropped(const Aggregation* a) { return a->dropped; }

// Bytes that can still be allocated
int gpu_memory_available(u64* bytes) {
    return guarded([&] {
        sms();   // sets mustStayFree
        size_t avail, total;
        CHECK(cudaMemGetInfo(&avail, &total));
        avail += devicePool.idleBytes;
        *bytes = avail > devicePool.mustStayFree ? avail - devicePool.mustStayFree : 0;
        *bytes = std::min<u64>(*bytes, devicePool.limit > devicePool.used ? devicePool.limit - devicePool.used : 0);
        return OK;
    });
}

// Upper bounds for what the next gpu_agg_add (rows > 0) or gpu_agg_finish (rows = 0) allocates. a = null: before gpu_agg_open
int gpu_agg_need(const Aggregation* a, const Chunk* c, u64 rows, int nulls, u64* bytes) {
    // the first rows after gpu_agg_open need no more than that, except to become wide
    if (!a) *bytes = rows ? Aggregation::needForOpen(c->rows) * (nulls ? 4 : 1) : 0;
    else *bytes = rows ? a->needForAdd(*c, rows, nulls) : a->needForFinish();
    return OK;
}

int gpu_agg_open(u64 bufferRows, int hasValues, int merging, void** out) {
    return guarded([&] { *out = new Aggregation(bufferRows, hasValues, merging); return OK; });
}
// Afterwards the chunk can be filled again
int gpu_agg_add(Aggregation* a, Chunk* c, u64 rows, int nulls) {
    return guarded([&] { a->add(*c, rows, nulls); return OK; });
}
int gpu_agg_reduction(Aggregation* a, u64* rows, u64* groups) {
    return guarded([&] { a->reduction(rows, groups); return OK; });
}
int gpu_agg_finish(Aggregation* a, u64* groups, int* wide) {
    return guarded([&] { return (Status)a->finish(groups, wide); });
}
int gpu_agg_read(Aggregation* a, ResultBuffer* b, u64 from, u64 n) {
    return guarded([&] { a->read(*b, from, n); return OK; });
}
int gpu_agg_close(Aggregation* a) {
    return guarded([&] { CHECK(cudaStreamSynchronize(0)); delete a; return OK; });
}
}
#pragma GCC visibility pop
