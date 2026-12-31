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
// Kernels and helpers shared by groupby_bench.cu (one-shot) and groupby_incremental.cu
// (persistent state, updated page by page).
#pragma once

#include <cstdio>
#include <random>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <functional>
#include <map>
#include <utility>
#include <vector>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cuda/std/functional>

using u64 = unsigned long long;
using i64 = long long;

#ifndef CHECK   // gpu_groupby.cu throws instead
#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);         \
            exit(1);                                                       \
        }                                                                  \
    } while (0)
#define FATAL(message) do { fprintf(stderr, "%s\n", message); exit(1); } while (0)
#endif

constexpr u64 EMPTY = ~0ULL;   // generated keys never have the top bit set
constexpr int BLOCK = 256;

// MurmurHash3 64-bit finalizer: cheap, good bit mixing
__host__ __device__ __forceinline__ u64 fmix64(u64 k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

// ---------------------------------------------------------------------------
// Test data: n rows, keys drawn from K distinct random 63-bit values.
// skew > 1 biases the choice toward a few keys (u^skew pushes u toward 0).
// groupby_cudf.py reproduces this bit for bit.
// ---------------------------------------------------------------------------
__global__ void genData(u64* keys, i64* vals, u64 n, u64 K, int skew) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        u64 h = fmix64(i + 0x9E3779B97F4A7C15ULL);
        double u = (double)(h >> 11) * 0x1.0p-53;   // uniform in [0, 1)
        double p = u;
        for (int s = 1; s < skew; s++) p *= u;
        u64 idx = (u64)(p * (double)K);
        if (idx >= K) idx = K - 1;
        keys[i] = fmix64(idx + 0x5851F42D4C957F2DULL) & 0x7FFFFFFFFFFFFFFFULL;
        vals[i] = (i64)(fmix64(i ^ 0xD1B54A32D192ED03ULL) % 1000ULL);
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------
// Warp-aggregated output slot reservation: one atomicAdd per warp instead of per thread.
// All 32 lanes must call this.
__device__ __forceinline__ u64 warpReserve(bool valid, u64* counter) {
    unsigned m = __ballot_sync(0xffffffffu, valid);
    int lane = threadIdx.x & 31;
    u64 base = 0;
    if (lane == 0 && m) base = atomicAdd(counter, (u64)__popc(m));
    base = __shfl_sync(0xffffffffu, base, 0);
    return base + __popc(m & ((1u << lane) - 1u));
}

// Combine rows with equal keys inside one warp. Returns true for one "leader" lane per
// distinct key, which receives that key's row count and value sum.
__device__ __forceinline__ bool warpCombine(u64 k, i64 v, unsigned activeMask, i64* buf,
                                            u64& cnt, i64& sum) {
    int lane = threadIdx.x & 31;
    unsigned peers = __match_any_sync(activeMask, k);
    buf[lane] = v;
    __syncwarp(activeMask);
    bool leader = lane == (__ffs(peers) - 1);
    if (leader) {
        i64 s = 0;
        for (unsigned m = peers; m; m &= m - 1) s += buf[__ffs(m) - 1];
        sum = s;
        cnt = __popc(peers);
    }
    __syncwarp(activeMask);
    return leader;
}

// ---------------------------------------------------------------------------
// Variant: basic hash (SoA)
// ---------------------------------------------------------------------------
__global__ void basicInsert(const u64* __restrict__ keys, const i64* __restrict__ vals, u64 n,
                            u64* tKeys, u64* tCnt, u64* tSum, u64 mask) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        u64 k = keys[i];
        u64 slot = fmix64(k) & mask;
        while (true) {
            u64 cur = tKeys[slot];
            if (cur == k) break;
            if (cur == EMPTY) {
                u64 prev = atomicCAS(&tKeys[slot], EMPTY, k);
                if (prev == EMPTY || prev == k) break;   // we claimed it, or someone inserted k
            }
            slot = (slot + 1) & mask;                    // linear probing
        }
        atomicAdd(&tCnt[slot], 1ULL);
        atomicAdd(&tSum[slot], (u64)vals[i]);
    }
}

__global__ void compactSoA(const u64* tKeys, const u64* tCnt, const u64* tSum, u64 cap,
                           u64* oKeys, u64* oCnt, u64* oSum, u64* counter) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 base = (u64)blockIdx.x * blockDim.x; base < cap; base += stride) {
        u64 i = base + threadIdx.x;
        bool valid = i < cap && tKeys[i] != EMPTY;
        u64 pos = warpReserve(valid, counter);
        if (valid) { oKeys[pos] = tKeys[i]; oCnt[pos] = tCnt[i]; oSum[pos] = tSum[i]; }
    }
}

// ---------------------------------------------------------------------------
// Variant: AoS hash + warp pre-aggregation
// ---------------------------------------------------------------------------
struct __align__(32) Slot { u64 key, cnt, sum, pad; };   // exactly one 32-byte sector

__global__ void initAoS(Slot* t, u64 cap) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < cap; i += stride)
        t[i] = Slot{EMPTY, 0, 0, 0};
}

__device__ __forceinline__ void aosUpsert(Slot* t, u64 mask, u64 k, u64 c, u64 s) {
    u64 slot = fmix64(k) & mask;
    while (true) {
        u64 cur = t[slot].key;
        if (cur == k) break;
        if (cur == EMPTY) {
            u64 prev = atomicCAS(&t[slot].key, EMPTY, k);
            if (prev == EMPTY || prev == k) break;
        }
        slot = (slot + 1) & mask;
    }
    atomicAdd(&t[slot].cnt, c);
    atomicAdd(&t[slot].sum, s);
}

// Where an insert kernel sends its aggregates: a global table that is known to be large enough
struct TableSink {
    Slot* t;
    u64 mask;
    __device__ __forceinline__ void upsert(u64 k, u64 c, u64 s) const { aosUpsert(t, mask, k, c, s); }
};

template <class Sink>
__global__ void __launch_bounds__(BLOCK)
aosWarpInsert(const u64* __restrict__ keys, const i64* __restrict__ vals, u64 n, Sink sink) {
    __shared__ i64 wbuf[BLOCK / 32][32];
    i64* buf = wbuf[threadIdx.x / 32];
    u64 stride = (u64)gridDim.x * blockDim.x;
    // Loop bound is uniform per warp so warp intrinsics see all lanes
    for (u64 base = (u64)blockIdx.x * blockDim.x; base < n; base += stride) {
        u64 i = base + threadIdx.x;
        bool active = i < n;
        unsigned am = __ballot_sync(0xffffffffu, active);
        if (!active) continue;
        u64 k = keys[i];
        u64 c; i64 s;
        if (warpCombine(k, vals[i], am, buf, c, s)) sink.upsert(k, c, (u64)s);
    }
}

__global__ void compactAoS(const Slot* t, u64 cap, u64* oKeys, u64* oCnt, u64* oSum, u64* counter) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 base = (u64)blockIdx.x * blockDim.x; base < cap; base += stride) {
        u64 i = base + threadIdx.x;
        Slot sl = (i < cap) ? t[i] : Slot{EMPTY, 0, 0, 0};
        bool valid = sl.key != EMPTY;
        u64 pos = warpReserve(valid, counter);
        if (valid) { oKeys[pos] = sl.key; oCnt[pos] = sl.cnt; oSum[pos] = sl.sum; }
    }
}

// ---------------------------------------------------------------------------
// Variant: shared-memory pre-aggregation (+ warp pre-aggregation) -> global AoS table
// ---------------------------------------------------------------------------
constexpr int SM_SLOTS  = 2048;   // per-block table: 2048 * (8+8+4) B = 40 KB shared memory
constexpr int SM_PROBES = 8;      // give up on shared memory after this many probes

// chunk = 0: the blocks take turns, 256 rows at a time, until all n rows are done.
// chunk > 0: block b handles only the rows [b * chunk, (b + 1) * chunk), for partitioned input.
template <class Sink>
__global__ void __launch_bounds__(BLOCK)
smemInsert(const u64* __restrict__ keys, const i64* __restrict__ vals, u64 n, u64 chunk, Sink sink) {
    __shared__ u64 sk[SM_SLOTS];
    __shared__ u64 ss[SM_SLOTS];
    __shared__ unsigned sc[SM_SLOTS];
    __shared__ i64 wbuf[BLOCK / 32][32];
    i64* buf = wbuf[threadIdx.x / 32];

    for (int j = threadIdx.x; j < SM_SLOTS; j += BLOCK) { sk[j] = EMPTY; ss[j] = 0; sc[j] = 0; }
    __syncthreads();

    u64 stride = chunk ? BLOCK : (u64)gridDim.x * BLOCK;
    u64 begin = blockIdx.x * (chunk ? chunk : (u64)BLOCK);
    if (chunk && begin + chunk < n) n = begin + chunk;
    for (u64 base = begin; base < n; base += stride) {
        u64 i = base + threadIdx.x;
        bool active = i < n;
        unsigned am = __ballot_sync(0xffffffffu, active);
        if (!active) continue;
        u64 k = keys[i];
        u64 c; i64 s;
        if (!warpCombine(k, vals[i], am, buf, c, s)) continue;

        // Use different hash bits than the global table to avoid correlated clustering
        int s0 = (int)(fmix64(k) >> 40) & (SM_SLOTS - 1);
        bool done = false;
        for (int p = 0; p < SM_PROBES; p++) {
            int sl = (s0 + p) & (SM_SLOTS - 1);
            u64 cur = sk[sl];
            if (cur == EMPTY) {
                u64 prev = atomicCAS(&sk[sl], EMPTY, k);
                cur = (prev == EMPTY) ? k : prev;
            }
            if (cur == k) {
                atomicAdd(&sc[sl], (unsigned)c);
                atomicAdd(&ss[sl], (u64)s);
                done = true;
                break;
            }
        }
        if (!done) sink.upsert(k, c, (u64)s);   // shared table too full: go global
    }
    __syncthreads();

    // Flush this block's partial aggregates into the global table
    for (int j = threadIdx.x; j < SM_SLOTS; j += BLOCK)
        if (sk[j] != EMPTY) sink.upsert(sk[j], sc[j], ss[j]);
}

// ---------------------------------------------------------------------------
// Variant: radix partitioning on the hash, then one shared-memory table per partition
//
// fmix64 is a bijection, so the hash can stand in for the key everywhere: partition on its
// top bits, pick the slot from its low bits, compare whole hashes, and invert it on output.
// ---------------------------------------------------------------------------
constexpr int PART_KEYS     = SM_SLOTS / 2;   // target groups per partition (50% load)
constexpr int PART_MIN_BITS = 8;              // one 8-bit radix pass
constexpr int PART_MAX_BITS = 16;             // two 8-bit radix passes

__host__ __device__ __forceinline__ u64 unfmix64(u64 k) {
    k ^= k >> 33;
    k *= 0x9cb4b2f8129337dbULL;   // inverse of 0xc4ceb9fe1a85ec53 mod 2^64
    k ^= k >> 33;
    k *= 0x4f74430c22a54005ULL;   // inverse of 0xff51afd7ed558ccd mod 2^64
    k ^= k >> 33;
    return k;
}

// The seed makes the hashes of two aggregations independent. An aggregation returns its groups ordered
// by hash; if another one with the same hash reads them, it first gets the keys of a few partitions only.
__global__ void hashKeys(const u64* __restrict__ keys, u64* __restrict__ out, u64 n, u64 seed) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        out[i] = fmix64(keys[i] ^ seed);
}

// offs[p] = first row of partition p (binary search in the partitioned hashes); offs[parts] = n
__global__ void partOffsets(const u64* h, u64 n, int shift, unsigned parts, u64* offs) {
    for (unsigned p = blockIdx.x * blockDim.x + threadIdx.x; p <= parts; p += gridDim.x * blockDim.x) {
        u64 lo = 0, hi = n;
        while (lo < hi) {
            u64 mid = (lo + hi) / 2;
            if ((h[mid] >> shift) < p) lo = mid + 1; else hi = mid;
        }
        offs[p] = lo;
    }
}

struct Agg { u64 cnt, sum; };   // partial aggregate of one key

// Destinations for finished groups. Positions past cap are counted by the caller but not
// written, so the caller can see how much space is needed and retry.
struct OutWriter {     // final result: original keys, separate arrays
    u64 *keys, *cnt, *sum;
    u64 cap, seed;
    __device__ __forceinline__ void put(u64 pos, u64 h, u64 c, u64 s) const {
        if (pos < cap) { keys[pos] = unfmix64(h) ^ seed; cnt[pos] = c; sum[pos] = s; }
    }
};
struct StateWriter {   // intermediate result: hashed keys + partial aggregates
    u64* h;
    Agg* a;
    u64 cap;
    __device__ __forceinline__ void put(u64 pos, u64 hash, u64 c, u64 s) const {
        if (pos < cap) { h[pos] = hash; a[pos] = Agg{c, s}; }
    }
};

// Find or claim the slot of hash k in a block's table; -1 if the table is full
__device__ __forceinline__ int partSlot(u64* sk, unsigned* groups, u64 k, u64 emptyHash) {
    int sl = (int)k & (SM_SLOTS - 1);
    for (int p = 0; p < SM_SLOTS; p++) {
        u64 cur = sk[sl];
        if (cur == emptyHash) {
            cur = atomicCAS(&sk[sl], emptyHash, k);
            if (cur == emptyHash) { atomicAdd(groups, 1u); return sl; }
        }
        if (cur == k) return sl;
        sl = (sl + 1) & (SM_SLOTS - 1);
    }
    return -1;
}

// Block b aggregates rows [begins[b], ends[b]), which must all be in one partition, plus (if sOffs
// is given) the partial aggregates of partition b. If that covers the whole partition, the
// groups found here are final, because all entries of a key are in the same partition.
// If a partition has more than SM_SLOTS groups the surplus entries are counted in *dropped and
// the result is incomplete.
// Count is the type of the shared-memory counters: 64-bit ones are noticeably slower (bigger
// tables, so fewer blocks fit on an SM) and only needed if a key can have 2^32 or more rows.
template <class Count, class Writer>
__global__ void __launch_bounds__(BLOCK)
partAggregate(const u64* __restrict__ h, const i64* __restrict__ vals, const u64* __restrict__ begins,
              const u64* __restrict__ ends, const u64* __restrict__ sh, const Agg* __restrict__ sa, const u64* __restrict__ sOffs,
              Writer out, u64* counter, u64* dropped, u64 seed) {
    __shared__ u64 sk[SM_SLOTS];
    __shared__ u64 ss[SM_SLOTS];
    extern __shared__ u64 dynamicShared[];   // dynamic because static memory is limited to 48 KB
    Count* sc = reinterpret_cast<Count*>(dynamicShared);   // SM_SLOTS entries
    __shared__ unsigned groups;
    __shared__ u64 cursor;
    __shared__ i64 wbuf[BLOCK / 32][32];
    i64* buf = wbuf[threadIdx.x / 32];

    u64 begin = begins[blockIdx.x], end = ends[blockIdx.x];
    u64 sBegin = sOffs ? sOffs[blockIdx.x] : 0, sEnd = sOffs ? sOffs[blockIdx.x + 1] : 0;
    if (begin == end && sBegin == sEnd) return;

    const u64 emptyHash = fmix64(EMPTY ^ seed);   // EMPTY is not a key, so no key has this hash
    for (int j = threadIdx.x; j < SM_SLOTS; j += BLOCK) { sk[j] = emptyHash; ss[j] = 0; sc[j] = 0; }
    if (threadIdx.x == 0) groups = 0;
    __syncthreads();

    for (u64 base = begin; base < end; base += BLOCK) {
        u64 i = base + threadIdx.x;
        bool active = i < end;
        unsigned am = __ballot_sync(0xffffffffu, active);
        if (!active) continue;
        u64 k = h[i];
        u64 c; i64 s;
        if (!warpCombine(k, vals[i], am, buf, c, s)) continue;
        int sl = partSlot(sk, &groups, k, emptyHash);
        if (sl < 0) { atomicAdd(dropped, c); continue; }
        atomicAdd(&sc[sl], (Count)c);
        atomicAdd(&ss[sl], (u64)s);
    }
    for (u64 i = sBegin + threadIdx.x; i < sEnd; i += BLOCK) {
        int sl = partSlot(sk, &groups, sh[i], emptyHash);
        if (sl < 0) { atomicAdd(dropped, sa[i].cnt); continue; }
        atomicAdd(&sc[sl], (Count)sa[i].cnt);
        atomicAdd(&ss[sl], sa[i].sum);
    }
    __syncthreads();

    // Reserve output space once per block, then hand out positions inside it
    if (threadIdx.x == 0) cursor = atomicAdd(counter, (u64)groups);
    __syncthreads();
    for (int j = threadIdx.x; j < SM_SLOTS; j += BLOCK) {
        bool valid = sk[j] != emptyHash;
        u64 pos = warpReserve(valid, &cursor);
        if (valid) out.put(pos, sk[j], sc[j], ss[j]);
    }
}

template <class Count, class Writer>
static void launchPartAggregate(unsigned blocks, const u64* h, const i64* vals, const u64* begins,
                                const u64* ends, const u64* sh, const Agg* sa, const u64* sOffs, Writer out, u64* counter, u64* dropped, u64 seed) {
    constexpr int dynamicBytes = SM_SLOTS * sizeof(Count);
    CHECK(cudaFuncSetAttribute((partAggregate<Count, Writer>), cudaFuncAttributeMaxDynamicSharedMemorySize, dynamicBytes));
    partAggregate<Count, Writer><<<blocks, BLOCK, dynamicBytes>>>(h, vals, begins, ends, sh, sa, sOffs, out, counter, dropped, seed);
}

// ---------------------------------------------------------------------------
// Variant: stream (see StreamAgg below)
// ---------------------------------------------------------------------------
struct StreamCounters { u64 tableGroups, state, groups, dropped, hotChunks; };

// Global table with a limit on the number of groups. Once it is reached, keys that are not in
// the table are appended to an overflow list as partial aggregates (hashed, like all state).
struct BoundedSink {
    Slot* t;
    u64 mask, limit;
    u64* groups;       // groups in the table
    u64* ovfHash;
    Agg* ovfAgg;
    u64* ovfCount;
    u64 seed;
    __device__ __forceinline__ void upsert(u64 k, u64 c, u64 s) const {
        u64 h = fmix64(k ^ seed);
        u64 slot = h & mask;
        while (true) {
            u64 cur = t[slot].key;
            if (cur == k) break;
            if (cur == EMPTY) {
                // Threads already past this check can overshoot the limit, by at most one
                // group each, which is why the table is twice as large as the limit
                if (*(volatile u64*)groups >= limit) {
                    u64 pos = atomicAdd(ovfCount, 1ULL);
                    ovfHash[pos] = h;
                    ovfAgg[pos] = Agg{c, s};
                    return;
                }
                u64 prev = atomicCAS(&t[slot].key, EMPTY, k);
                if (prev == EMPTY) { atomicAdd(groups, 1ULL); break; }
                if (prev == k) break;
            }
            slot = (slot + 1) & mask;
        }
        atomicAdd(&t[slot].cnt, c);
        atomicAdd(&t[slot].sum, s);
    }
};

// Find partitions with more than maxRows rows (they contain hot keys) and cut them into chunks
// of at most maxRows, so that many blocks can share the work. ends[p] becomes the end of
// partition p for the final aggregation, which leaves out the rows of the partitions cut here.
__global__ void splitHot(const u64* offs, unsigned parts, u64 maxRows, u64* ends,
                         u64* chunkBegin, u64* chunkEnd, u64* chunkCount) {
    for (unsigned p = blockIdx.x * blockDim.x + threadIdx.x; p < parts; p += gridDim.x * blockDim.x) {
        u64 begin = offs[p], end = offs[p + 1];
        if (end - begin <= maxRows) { ends[p] = end; continue; }
        ends[p] = begin;
        u64 chunks = (end - begin + maxRows - 1) / maxRows;
        u64 pos = atomicAdd(chunkCount, chunks);
        for (u64 c = 0; c < chunks; c++) {
            u64 b = begin + c * maxRows;
            chunkBegin[pos + c] = b;
            chunkEnd[pos + c] = b + maxRows < end ? b + maxRows : end;
        }
    }
}

// Append all groups of the global table to the state
__global__ void tableToState(const Slot* t, u64 cap, u64* oHash, Agg* oAgg, u64* counter, u64 seed) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 base = (u64)blockIdx.x * blockDim.x; base < cap; base += stride) {
        u64 i = base + threadIdx.x;
        Slot sl = (i < cap) ? t[i] : Slot{EMPTY, 0, 0, 0};
        bool valid = sl.key != EMPTY;
        u64 pos = warpReserve(valid, counter);
        if (valid) { oHash[pos] = fmix64(sl.key ^ seed); oAgg[pos] = Agg{sl.cnt, sl.sum}; }
    }
}

// Partial results of another aggregation -> state entries
__global__ void partialsToState(const u64* __restrict__ keys, const u64* __restrict__ cnt, const i64* __restrict__ sum,
                                u64 n, u64* oHash, Agg* oAgg, u64 seed) {
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        oHash[i] = fmix64(keys[i] ^ seed);
        oAgg[i] = Agg{cnt[i], (u64)sum[i]};
    }
}

// ---------------------------------------------------------------------------
// Sort variant helper: int run counts -> u64, and publish group count
// ---------------------------------------------------------------------------
__global__ void widenCounts(const int* in, u64* out, const int* numRuns, u64* groups) {
    int g = *numRuns;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < g; i += gridDim.x * blockDim.x)
        out[i] = (u64)in[i];
    if (blockIdx.x == 0 && threadIdx.x == 0) *groups = (u64)g;
}

// ---------------------------------------------------------------------------
// Order-independent checksums of a result: sum(key*count), sum(key^sum), sum(count)
// ---------------------------------------------------------------------------
__global__ void checksum(const u64* k, const u64* c, const u64* s, u64 g, u64* out) {
    u64 a = 0, b = 0, d = 0;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < g; i += stride) {
        a += k[i] * c[i];
        b += k[i] ^ s[i];
        d += c[i];
    }
    atomicAdd(&out[0], a);
    atomicAdd(&out[1], b);
    atomicAdd(&out[2], d);
}

struct Check { u64 groups, cs1, cs2, rows; };

static Check getCheck(const u64* oKeys, const u64* oCnt, const u64* oSum, const u64* dGroups,
                      u64* dCs, int grid) {
    Check r{};
    CHECK(cudaMemcpy(&r.groups, dGroups, sizeof(u64), cudaMemcpyDeviceToHost));
    CHECK(cudaMemset(dCs, 0, 3 * sizeof(u64)));
    checksum<<<grid, BLOCK>>>(oKeys, oCnt, oSum, r.groups, dCs);
    CHECK(cudaGetLastError());
    u64 h[3];
    CHECK(cudaMemcpy(h, dCs, sizeof(h), cudaMemcpyDeviceToHost));
    r.cs1 = h[0]; r.cs2 = h[1]; r.rows = h[2];
    return r;
}

template <class F>
static float timeIt(F&& f, int reps = 3) {
    f();                                   // warm-up
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int r = 0; r < reps; r++) {
        CHECK(cudaEventRecord(a));
        f();
        CHECK(cudaEventRecord(b));
        CHECK(cudaEventSynchronize(b));
        CHECK(cudaGetLastError());
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best;
}

static u64 nextPow2(u64 x) { u64 p = 1; while (p < x) p <<= 1; return p; }

static void printRow(const char* name, float ms, u64 n, const Check& c, const Check& ref,
                     const char* note = "") {
    bool ok = c.groups == ref.groups && c.cs1 == ref.cs1 && c.cs2 == ref.cs2 && c.rows == n;
    printf("  %-12s %9.2f ms %9.0f Mrows/s %7.0f GB/s   %s%s\n", name, ms,
           n / (ms * 1e3), n * 16.0 / (ms * 1e6), ok ? "OK" : "WRONG", note);
}

// ---------------------------------------------------------------------------
// The two best algorithms, packaged so that hash auto runs exactly the same code as their own
// rows. The constructor allocates scratch memory (not timed), run() does the aggregation.
// ---------------------------------------------------------------------------
struct Input  { const u64* keys; const i64* vals; u64 n; };
struct Output { u64 *keys, *cnt, *sum, *groups; };

struct SmemAgg {
    int sms;
    u64 cap;
    Slot* t;

    SmemAgg(u64 K, int sms) : sms(sms), cap(nextPow2(std::max<u64>(2 * K, 1024))) {   // load <= 50%
        CHECK(cudaMalloc(&t, cap * sizeof(Slot)));
    }
    ~SmemAgg() { CHECK(cudaFree(t)); }
    SmemAgg(const SmemAgg&) = delete;
    SmemAgg& operator=(const SmemAgg&) = delete;

    void run(const Input& in, const Output& out) {
        initAoS<<<sms * 8, BLOCK>>>(t, cap);
        CHECK(cudaMemsetAsync(out.groups, 0, sizeof(u64)));
        smemInsert<<<sms * 2, BLOCK>>>(in.keys, in.vals, in.n, 0, TableSink{t, cap - 1});   // 40 KB smem -> 2 blocks/SM
        compactAoS<<<sms * 8, BLOCK>>>(t, cap, out.keys, out.cnt, out.sum, out.groups);
    }
};

struct PartAgg {
    int sms, bits = PART_MIN_BITS, shift;
    unsigned parts;
    u64 *hKeys, *pKeys, *offs, *dDropped;
    i64* pVals;
    void* temp;
    size_t tempBytes = 0;

    PartAgg(u64 K, u64 n, int sms) : sms(sms) {
        while (bits < PART_MAX_BITS && (K >> bits) > PART_KEYS) bits++;
        parts = 1u << bits;
        shift = 64 - bits;
        CHECK(cudaMalloc(&hKeys, n * sizeof(u64)));
        CHECK(cudaMalloc(&pKeys, n * sizeof(u64)));
        CHECK(cudaMalloc(&pVals, n * sizeof(i64)));
        CHECK(cudaMalloc(&offs, (parts + 1) * sizeof(u64)));
        CHECK(cudaMalloc(&dDropped, sizeof(u64)));
        CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, hKeys, pKeys, pVals, pVals, (int)n, shift, 64));
        CHECK(cudaMalloc(&temp, tempBytes));
    }
    ~PartAgg() {
        CHECK(cudaFree(hKeys)); CHECK(cudaFree(pKeys)); CHECK(cudaFree(pVals));
        CHECK(cudaFree(offs)); CHECK(cudaFree(dDropped)); CHECK(cudaFree(temp));
    }
    PartAgg(const PartAgg&) = delete;
    PartAgg& operator=(const PartAgg&) = delete;

    void run(const Input& in, const Output& out) {
        CHECK(cudaMemsetAsync(out.groups, 0, sizeof(u64)));
        CHECK(cudaMemsetAsync(dDropped, 0, sizeof(u64)));
        hashKeys<<<sms * 8, BLOCK>>>(in.keys, hKeys, in.n, 0);
        size_t tb = tempBytes;
        CHECK(cub::DeviceRadixSort::SortPairs(temp, tb, hKeys, pKeys, in.vals, pVals, (int)in.n, shift, 64));
        partOffsets<<<parts / BLOCK + 1, BLOCK>>>(pKeys, in.n, shift, parts, offs);
        launchPartAggregate<unsigned>(parts, pKeys, pVals, offs, offs + 1, nullptr, nullptr, nullptr,
                            OutWriter{out.keys, out.cnt, out.sum, ~0ULL, 0}, out.groups, dDropped, 0);
    }

    void reportDropped() const {
        u64 dropped;
        CHECK(cudaMemcpy(&dropped, dDropped, sizeof(u64), cudaMemcpyDeviceToHost));
        if (dropped) printf("  hash part: %llu rows dropped, partition table overflow\n", dropped);
    }
};

// Up to this many keys hash auto uses hash smem, above it hash part. Measured on an RTX 5070 Ti
// with 100M rows: at 1M keys hash part is faster on uniform keys (16 vs 20 ms) but much slower
// on heavily skewed ones (33 vs 13 ms), so 1M itself goes to hash smem.
constexpr u64 AUTO_SMEM_MAX_KEYS = 1000000;

// ---------------------------------------------------------------------------
// Streaming aggregation: call addPage() as data arrives, then finish(). Nothing about the data
// is known in advance.
//
//   TABLE mode (start): hash smem into a fixed global table of STREAM_TABLE_SLOTS.
//   PART mode: entered when the table reaches STREAM_MAX_GROUPS, and never left. Rows are
//       buffered (hashed); whenever the buffer is full, and in finish(), rows and state are
//       radix-partitioned and each partition is aggregated in shared memory. Partitions made
//       large by hot keys are first pre-aggregated by many blocks in parallel (splitHot).
//
// "State" is a list of partial aggregates (hash, count, sum). A key may occur in it more than
// once: merging combines duplicates. The table and its overflow become state at the switch.
//
// Pages are device memory and may be reused by later work on the same (default) stream as soon
// as addPage() returns. Buffers are kept by reset(), so a reused object does not allocate.
// Keys must not be EMPTY (~0).
// ---------------------------------------------------------------------------
constexpr u64 STREAM_TABLE_SLOTS = 1ULL << 21;               // 64 MB
constexpr u64 STREAM_MAX_GROUPS  = STREAM_TABLE_SLOTS / 2;   // about AUTO_SMEM_MAX_KEYS
constexpr u64 STREAM_STAGE_ROWS  = 1ULL << 21;   // smaller pages are collected up to this size
constexpr u64 STREAM_MIN_CHUNK   = 1ULL << 21;   // TABLE mode checks for a full table after each
constexpr u64 STREAM_MAX_CHUNK   = 1ULL << 24;   // chunk; chunks double in size up to the maximum
constexpr u64 STREAM_PART_GROUPS = 1536;         // worst-case average groups per partition
constexpr u64 STREAM_HOT_ROWS    = 1ULL << 14;   // split partitions with more rows than this
#ifndef STREAM_WIDE_COUNT_ROWS                   // from this many rows on, use 64-bit counters
#define STREAM_WIDE_COUNT_ROWS (1ULL << 32)
#endif

// Freed device memory is kept for reuse, because cudaMalloc/cudaFree are slow (as with RMM's pool
// in cuDF, or any real engine). Safe because all work using it is on one stream, in order.
// Idle memory is given back before the GPU runs full: under WSL, allocating too much does not
// fail but silently moves memory to the CPU's RAM, which makes everything 40x slower or worse.
struct DevicePool {
    std::multimap<u64, void*> idle;
    std::map<void*, u64> sizes;
    u64 used = 0, peak = 0;   // bytes handed out
    u64 idleBytes = 0;
    static constexpr u64 KEEP_FREE = 1500ULL << 20;
    u64 mustStayFree = 0;     // if set, running out of memory is an error instead of paging
    u64 limit = ~0ULL;        // for `used`
    std::function<bool()> reclaim;   // frees memory of something less important when there is not enough, or returns false

    void* alloc(u64 bytes) {
        u64 step = std::max<u64>(nextPow2(bytes) / 16, 256);   // at most 12.5% larger than asked for
        bytes = (bytes + step - 1) / step * step;
        void* p = nullptr;
        while (!p) {
            auto it = idle.lower_bound(bytes);
            if (used + bytes > limit) {
                if (!reclaim || !reclaim()) FATAL("not enough GPU memory");
            }
            else if (it != idle.end() && it->first <= bytes + bytes / 4) { bytes = it->first; p = it->second; idle.erase(it); idleBytes -= bytes; }
            else {
                size_t avail, total;
                CHECK(cudaMemGetInfo(&avail, &total));
                if (avail < bytes + KEEP_FREE && !idle.empty()) { trim(); CHECK(cudaMemGetInfo(&avail, &total)); }
                if (mustStayFree && avail < bytes + mustStayFree) {
                    if (!reclaim || !reclaim()) FATAL("not enough GPU memory");
                    continue;
                }
                if (cudaMalloc(&p, bytes) != cudaSuccess) { trim(); CHECK(cudaMalloc(&p, bytes)); }
                sizes[p] = bytes;
            }
        }
        used += bytes;
        peak = std::max(peak, used);
        return p;
    }
    void free(void* p) {
        if (!p) return;
        used -= sizes[p];
        idleBytes += sizes[p];
        idle.emplace(sizes[p], p);
    }
    void trim() {
        CHECK(cudaDeviceSynchronize());
        while (!idle.empty()) {
            void* p = idle.begin()->second;
            idle.erase(idle.begin());
            sizes.erase(p);
            CHECK(cudaFree(p));
        }
        idleBytes = 0;
    }
};
static DevicePool devicePool;

template <class T>
struct DeviceBuffer {
    T* p = nullptr;
    u64 cap = 0;
    DeviceBuffer() = default;
    DeviceBuffer(DeviceBuffer&& o) noexcept : p(std::exchange(o.p, nullptr)), cap(std::exchange(o.cap, 0)) {}
    DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
        std::swap(p, o.p);
        std::swap(cap, o.cap);
        return *this;
    }
    ~DeviceBuffer() { devicePool.free(p); }
    void grow(u64 n, u64 keep) {   // preserves the first keep elements
        if (n <= cap) return;
        T* q = (T*)devicePool.alloc(n * sizeof(T));
        if (keep) CHECK(cudaMemcpyAsync(q, p, keep * sizeof(T), cudaMemcpyDeviceToDevice));
        devicePool.free(p);
        p = q;
        cap = n;
    }
    void reserve(u64 n) {   // does not preserve the contents
        if (n <= cap) return;
        devicePool.free(p);
        p = nullptr;   // alloc can throw; the destructor must not free the memory again
        cap = 0;
        p = (T*)devicePool.alloc(n * sizeof(T));
        cap = n;
    }
};

class StreamAgg {
public:
    StreamAgg(int sms, u64 bufferRows) : sms(sms), bufferRows(bufferRows) {
        table.reserve(STREAM_TABLE_SLOTS);
        counters.reserve(1);
        stageKeys.reserve(STREAM_STAGE_ROWS);
        stageVals.reserve(STREAM_STAGE_ROWS);
        reset();
    }

    void reset() {
        initAoS<<<sms * 8, BLOCK>>>(table.p, STREAM_TABLE_SLOTS);
        CHECK(cudaMemsetAsync(counters.p, 0, sizeof(StreamCounters)));
        partMode = false;
        staged = rows = state = totalRows = 0;
        chunk = STREAM_MIN_CHUNK;
        merges = 0;
        preparedBits = 0;
        hot = 0;
        mergedRows = 0;
        mergeAt = bufferRows;
    }

    void addPage(const u64* keys, const i64* vals, u64 n) {
        totalRows += n;
        if (partMode) { bufferAppend(keys, vals, n); return; }
        if (staged + n > STREAM_STAGE_ROWS) drainStage();
        if (partMode || n >= STREAM_STAGE_ROWS) { consume(keys, vals, n); return; }
        CHECK(cudaMemcpyAsync(stageKeys.p + staged, keys, n * sizeof(u64), cudaMemcpyDeviceToDevice));
        CHECK(cudaMemcpyAsync(stageVals.p + staged, vals, n * sizeof(i64), cudaMemcpyDeviceToDevice));
        staged += n;
        // Not only when the next page arrives: then it is known before that page whether it needs the row buffers
        if (staged + n > STREAM_STAGE_ROWS) drainStage();
    }

    // Upper bounds for the memory that the next call allocates on top of what is in use, so that a
    // caller can wait until there is enough. Pages must not be larger than STREAM_STAGE_ROWS.
    static u64 needForOpen() { return STREAM_TABLE_SLOTS * sizeof(Slot) + STREAM_STAGE_ROWS * 16 + TABLE_STATE * ENTRY; }
    u64 needForPage(u64 n) const {
        if (!partMode) return missing(TABLE_STATE, stateCur);
        u64 need = rowHash[0].cap ? 0 : 4 * bufferRows * sizeof(u64);
        if (rows + n > bufferRows || preparedBits) need += needForMerge(rows * ENTRY);   // every row can be a new group
        return need;
    }
    u64 needForPartials(u64 n) const {
        u64 need = state + n > mergeAt ? needForMerge(0) : 0;
        u64 cap = stateCap(stateCur);
        if (state + n > cap) need += std::max(state + n, 2 * cap) * ENTRY;   // copied, so the old ones are still there
        return need;
    }
    // With an output of 24 bytes for each of at most maxGroups() groups
    u64 needForFinish() const {
        if (partMode) return needForMerge(24 * maxGroups());
        return 24 * maxGroups() + (staged ? 3 * TABLE_STATE * ENTRY + SCRATCH : 0);   // the last rows can fill the table
    }
    // At least this much is freed with the object
    u64 held() const {
        return table.cap * sizeof(Slot) + stageKeys.cap * 16 + (stateCap(0) + stateCap(1)) * ENTRY
             + (rowHash[0].cap + rowHash[1].cap + rowVal[0].cap + rowVal[1].cap) * 8;
    }
    u64 maxGroups() const { return partMode ? state + rows : std::min(totalRows, STREAM_TABLE_SLOTS + staged); }

    // Adds partial results (key, count, sum), whose keys can repeat, instead of rows. They are
    // appended to the state, which is merged when it has doubled. Not to be mixed with addPage().
    void addPartials(const u64* keys, const u64* cnt, const i64* sum, u64 n) {
        partMode = true;
        totalRows = STREAM_WIDE_COUNT_ROWS;   // unknown: use 64-bit counts
        if (state + n > mergeAt) {
            mergeBuffer();
            mergeAt = std::max(bufferRows, 2 * state);
        }
        u64 cap = std::min(stateHash[stateCur].cap, stateAgg[stateCur].cap);
        if (state + n > cap) {
            stateHash[stateCur].grow(std::max(state + n, 2 * cap), state);
            stateAgg[stateCur].grow(std::max(state + n, 2 * cap), state);
        }
        partialsToState<<<sms * 8, BLOCK>>>(keys, cnt, sum, n, stateHash[stateCur].p + state, stateAgg[stateCur].p + state, seed);
        state += n;
        preparedBits = 0;
    }

    // How far the rows merged so far were reduced. Only changes when a full buffer is merged.
    u64 rowsMerged() const { return merges ? mergedRows : 0; }
    u64 groupsMerged() const { return groupsAfterMerge; }

    // Returns the number of groups (also stored in *out.groups). If it is larger than outCap the
    // result is incomplete: call finish() again with larger arrays.
    u64 finish(const Output& out, u64 outCap) {
        drainStage();
        if (partMode) return merge(OutWriter{out.keys, out.cnt, out.sum, outCap, seed}, out.groups);
        u64 groups = readCounters().tableGroups;
        CHECK(cudaMemsetAsync(out.groups, 0, sizeof(u64)));
        if (groups <= outCap)
            compactAoS<<<sms * 8, BLOCK>>>(table.p, STREAM_TABLE_SLOTS, out.keys, out.cnt, out.sum, out.groups);
        return groups;
    }

    bool switched() const { return partMode; }
    int mergeCount() const { return merges; }
    u64 hotChunks() const { return hot; }

private:
    static constexpr u64 ENTRY = sizeof(u64) + sizeof(Agg);                          // of the state
    static constexpr u64 TABLE_STATE = STREAM_STAGE_ROWS + STREAM_TABLE_SLOTS;      // state that TABLE mode can need
    static constexpr u64 SCRATCH = 64ULL << 20;

    u64 stateCap(int i) const { return std::min(stateHash[i].cap, stateAgg[i].cap); }
    u64 missing(u64 entries, int i) const { return entries > stateCap(i) ? (entries - stateCap(i)) * ENTRY : 0; }
    // prepare(), then a new state as large as the old one, and `more` bytes
    u64 needForMerge(u64 more) const {
        u64 hotGroups = rows ? (2 * (rows / STREAM_HOT_ROWS) + 1) * SM_SLOTS : 0;
        // grow() copies one array after the other; the larger one is Agg
        bool grows = state + hotGroups > stateCap(stateCur);
        u64 copying = grows ? (state + hotGroups) * sizeof(Agg) + hotGroups * sizeof(u64) : 0;
        u64 merging = (grows ? hotGroups * ENTRY : 0) + missing(state + hotGroups, 1 - stateCur) + more;
        return std::max(copying, merging) + (rows + state) / 16 + SCRATCH;
    }

    static u64 randomSeed() { std::random_device d; return ((u64)d() << 32) | d(); }

    int sms;
    u64 bufferRows;
    u64 seed = randomSeed();   // random, because the other aggregation can be in another process
    bool partMode;
    u64 staged, rows, state;   // entries in the stage, the row buffer and the state
    u64 totalRows;             // everything passed to addPage()
    u64 chunk;
    int merges;
    int preparedBits;          // if not 0, prepare() has run and nothing was added since
    u64 mergedRows;            // rows that are in the table or state, not in the buffer
    u64 groupsAfterMerge = 0;
    u64 mergeAt;               // addPartials: merge when the state would become larger
    u64 hot;                   // chunks cut from hot partitions, for information
    DeviceBuffer<Slot> table;
    DeviceBuffer<StreamCounters> counters;
    DeviceBuffer<u64> stageKeys;
    DeviceBuffer<i64> stageVals;
    // Pairs of buffers for out-of-place sorting; rowCur/stateCur is the one holding the data
    DeviceBuffer<u64> rowHash[2], stateHash[2];
    DeviceBuffer<i64> rowVal[2];
    DeviceBuffer<Agg> stateAgg[2];
    int rowCur = 0, stateCur = 0;
    DeviceBuffer<u64> rowOffs, rowEnds, stateOffs, chunkBegin, chunkEnd;
    DeviceBuffer<char> temp;

    StreamCounters readCounters() {
        StreamCounters c;
        CHECK(cudaMemcpy(&c, counters.p, sizeof(c), cudaMemcpyDeviceToHost));
        return c;
    }

    void reserveState(int i, u64 n) { stateHash[i].reserve(n); stateAgg[i].reserve(n); }

    void drainStage() {
        u64 n = staged;
        staged = 0;
        if (n) consume(stageKeys.p, stageVals.p, n);
    }

    void consume(const u64* keys, const i64* vals, u64 n) {
        while (n && !partMode) {
            u64 c = std::min(n, chunk);
            chunk = std::min(chunk * 2, STREAM_MAX_CHUNK);
            tableInsert(keys, vals, c);
            keys += c; vals += c; n -= c;
        }
        if (n) bufferAppend(keys, vals, n);
    }

    void tableInsert(const u64* keys, const i64* vals, u64 n) {
        // Worst case: every row overflows, and then the whole table is appended
        reserveState(stateCur, n + STREAM_TABLE_SLOTS);
        BoundedSink sink{table.p, STREAM_TABLE_SLOTS - 1, STREAM_MAX_GROUPS, &counters.p->tableGroups,
                         stateHash[stateCur].p, stateAgg[stateCur].p, &counters.p->state, seed};
        smemInsert<<<sms * 2, BLOCK>>>(keys, vals, n, 0, sink);
        mergedRows += n;
        if (readCounters().tableGroups < STREAM_MAX_GROUPS) return;

        tableToState<<<sms * 8, BLOCK>>>(table.p, STREAM_TABLE_SLOTS, stateHash[stateCur].p,
                                         stateAgg[stateCur].p, &counters.p->state, seed);
        state = readCounters().state;
        partMode = true;
    }

    void bufferAppend(const u64* keys, const i64* vals, u64 n) {
        for (int i = 0; i < 2; i++) { rowHash[i].reserve(bufferRows); rowVal[i].reserve(bufferRows); }   // the first time
        while (n) {
            if (rows == bufferRows || preparedBits) mergeBuffer();
            u64 c = std::min(n, bufferRows - rows);
            hashKeys<<<sms * 8, BLOCK>>>(keys, rowHash[rowCur].p + rows, c, seed);
            CHECK(cudaMemcpyAsync(rowVal[rowCur].p + rows, vals, c * sizeof(i64), cudaMemcpyDeviceToDevice));
            rows += c; keys += c; vals += c; n -= c;
        }
    }

    template <class V>
    void partition(DeviceBuffer<u64>* h, DeviceBuffer<V>* v, int& cur, u64 n, int bits, DeviceBuffer<u64>& offs) {
        int shift = 64 - bits;
        if (n) {
            cub::DoubleBuffer<u64> dh(h[cur].p, h[1 - cur].p);
            cub::DoubleBuffer<V> dv(v[cur].p, v[1 - cur].p);
            size_t bytes = 0;
            CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, dh, dv, (int)n, shift, 64));
            temp.reserve(bytes);
            CHECK(cub::DeviceRadixSort::SortPairs(temp.p, bytes, dh, dv, (int)n, shift, 64));
            if (dh.Current() != h[cur].p) cur = 1 - cur;
        }
        unsigned parts = 1u << bits;
        offs.reserve(parts + 1);
        partOffsets<<<parts / BLOCK + 1, BLOCK>>>(h[cur].p, n, shift, parts, offs.p);
    }

    // Partition rows and state, and pre-aggregate the hot partitions. That moves rows into the
    // state, so it must happen only once for the same rows; preparedBits keeps track of it.
    void prepare() {
        if (preparedBits) return;
        merges++;
        // The number of groups is unknown, so allow for every entry being its own group
        int bits = PART_MIN_BITS;
        while (((rows + state) >> bits) >= STREAM_PART_GROUPS) bits++;
        partition(rowHash, rowVal, rowCur, rows, bits, rowOffs);
        preaggregateHot(1u << bits);
        reserveState(1 - stateCur, state);
        partition(stateHash, stateAgg, stateCur, state, bits, stateOffs);
        preparedBits = bits;
    }

    void preaggregateHot(unsigned parts) {
        rowEnds.reserve(parts);
        u64 maxChunks = 2 * (rows / STREAM_HOT_ROWS) + 1;   // a split partition has > 1 full chunk
        chunkBegin.reserve(maxChunks);
        chunkEnd.reserve(maxChunks);
        CHECK(cudaMemsetAsync(&counters.p->hotChunks, 0, sizeof(u64)));
        splitHot<<<parts / BLOCK + 1, BLOCK>>>(rowOffs.p, parts, STREAM_HOT_ROWS, rowEnds.p,
                                               chunkBegin.p, chunkEnd.p, &counters.p->hotChunks);
        u64 chunks = readCounters().hotChunks;
        if (!chunks) return;
        hot += chunks;

        u64 maxPartials = chunks * SM_SLOTS;
        stateHash[stateCur].grow(state + maxPartials, state);
        stateAgg[stateCur].grow(state + maxPartials, state);
        StateWriter out{stateHash[stateCur].p + state, stateAgg[stateCur].p + state, maxPartials};
        state += launchAggregate((unsigned)chunks, chunkBegin.p, chunkEnd.p, nullptr, out, &counters.p->groups);
    }

    // Rows [begins[b], ends[b]) and, if sOffs is given, partition b of the state, for each block b
    template <class Writer>
    u64 launchAggregate(unsigned blocks, const u64* begins, const u64* ends, const u64* sOffs,
                        Writer out, u64* dGroups) {
        CHECK(cudaMemsetAsync(dGroups, 0, sizeof(u64)));
        auto launch = totalRows < STREAM_WIDE_COUNT_ROWS ? launchPartAggregate<unsigned, Writer>
                                                         : launchPartAggregate<u64, Writer>;
        launch(blocks, rowHash[rowCur].p, rowVal[rowCur].p, begins, ends,
               stateHash[stateCur].p, stateAgg[stateCur].p, sOffs, out, dGroups, &counters.p->dropped, seed);
        CHECK(cudaGetLastError());
        u64 groups;
        CHECK(cudaMemcpy(&groups, dGroups, sizeof(u64), cudaMemcpyDeviceToHost));
        u64 dropped = readCounters().dropped;
        if (dropped) FATAL(("stream: partition table overflow, " + std::to_string(dropped) + " rows of " + std::to_string(rows) +
                            " + state " + std::to_string(state) + ", groups " + std::to_string(groups) + ", blocks " +
                            std::to_string(blocks) + ", bits " + std::to_string(preparedBits) + ", merge " + std::to_string(merges)).c_str());
        return groups;
    }

    // Rows + state -> out. Leaves the prepared inputs in place, so it can be repeated.
    template <class Writer>
    u64 merge(Writer out, u64* dGroups) {
        prepare();
        return launchAggregate(1u << preparedBits, rowOffs.p, rowEnds.p, stateOffs.p, out, dGroups);
    }

    // Rows + state -> new state, which makes the row buffer empty
    void mergeBuffer() {
        prepare();
        int dst = 1 - stateCur;
        reserveState(dst, state + rows / 4);   // a guess; if it is too small, use the exact size
        while (true) {
            u64 cap = std::min(stateHash[dst].cap, stateAgg[dst].cap);
            u64 groups = merge(StateWriter{stateHash[dst].p, stateAgg[dst].p, cap}, &counters.p->groups);
            if (groups <= cap) { state = groups; break; }
            reserveState(dst, groups);
        }
        stateCur = dst;
        mergedRows += rows;
        groupsAfterMerge = state;
        rows = 0;
        preparedBits = 0;
    }
};
