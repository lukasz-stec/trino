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
// libcudf (C++) version of the group-by benchmark, no Python involved:
//
//     SELECT key, count(*), sum(value) FROM t GROUP BY key
//
// The data generator, checksum and reporting match ../native/groupby_bench.cu, so for the same
// arguments the group counts and checksums printed by both programs must be identical.
//
// Build:  ./setup.sh   (once: installs libcudf + cmake into ~/micromamba, inside WSL)
//         ./build.sh
// Run:    gpu/target/bench/cudf/groupby_cudf [rows_in_millions=100] [skew=1]

#include <cudf/aggregation.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/groupby.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

#ifndef CUDF_VERSION_STRING
#define CUDF_VERSION_STRING "unknown"
#endif

using u64 = unsigned long long;
using i64 = long long;

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);         \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

constexpr int BLOCK = 256;

// ---------------------------------------------------------------------------
// Test data: keep fmix64 and genData identical to groupby_bench.cu
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ u64 fmix64(u64 k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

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

// Same order-independent checksums as groupby_bench.cu: sum(key*count), sum(key^sum),
// sum(count). The only difference is that libcudf returns counts as 32-bit ints.
__global__ void checksum(const i64* k, const int* c, const i64* s, u64 g, u64* out) {
    u64 a = 0, b = 0, d = 0;
    u64 stride = (u64)gridDim.x * blockDim.x;
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < g; i += stride) {
        a += (u64)k[i] * (u64)c[i];
        b += (u64)k[i] ^ (u64)s[i];
        d += (u64)c[i];
    }
    atomicAdd(&out[0], a);
    atomicAdd(&out[1], b);
    atomicAdd(&out[2], d);
}

// ---------------------------------------------------------------------------
// The query
// ---------------------------------------------------------------------------
using Result = std::pair<std::unique_ptr<cudf::table>,
                         std::vector<cudf::groupby::aggregation_result>>;

static Result runGroupby(cudf::column_view keys, cudf::column_view vals) {
    cudf::groupby::groupby gb(cudf::table_view(std::vector<cudf::column_view>{keys}));
    std::vector<cudf::groupby::aggregation_request> reqs(1);
    reqs[0].values = vals;
    reqs[0].aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
    reqs[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    return gb.aggregate(reqs);
}

static int run(int argc, char** argv) {
    u64 n    = (u64)((argc > 1 ? atof(argv[1]) : 100.0) * 1e6);
    int skew = std::max(1, argc > 2 ? atoi(argv[2]) : 1);
    if (n == 0 || n >= (1ULL << 31)) {   // cudf::size_type is a 32-bit int
        fprintf(stderr, "rows must be between 1 and 2147 million\n");
        return 1;
    }

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int grid = prop.multiProcessorCount * 8;
    printf("GPU: %s | %llu rows (%.1f GB of key+value input) | skew %d%s | libcudf %s\n\n",
           prop.name, n, n * 16.0 / 1e9, skew, skew == 1 ? " (uniform)" : "", CUDF_VERSION_STRING);

    // Inputs live outside the pool, so the pool only serves libcudf's own allocations
    u64 *dKeys, *dCs;
    i64* dVals;
    CHECK(cudaMalloc(&dKeys, n * sizeof(u64)));
    CHECK(cudaMalloc(&dVals, n * sizeof(i64)));
    CHECK(cudaMalloc(&dCs, 3 * sizeof(u64)));

    // libcudf allocates its hash table and results inside aggregate(). With a pool the timing
    // does not include cudaMalloc/cudaFree, which groupby_bench.cu also keeps out of its timing.
    rmm::mr::pool_memory_resource pool{rmm::mr::cuda_memory_resource{},
                                       rmm::percent_of_free_device_memory(70)};
    cudf::set_current_device_resource(pool);

    // Keys have the top bit clear, so viewing them as INT64 does not change their value
    cudf::column_view keys(cudf::data_type{cudf::type_id::INT64}, (cudf::size_type)n, dKeys, nullptr, 0);
    cudf::column_view vals(cudf::data_type{cudf::type_id::INT64}, (cudf::size_type)n, dVals, nullptr, 0);

    bool allOk = true;
    for (u64 K : {16ULL, 1000ULL, 100000ULL, 1000000ULL, 10000000ULL, 50000000ULL}) {
        if (K > n) continue;
        genData<<<grid, BLOCK>>>(dKeys, dVals, n, K, skew);
        CHECK(cudaGetLastError());

        Result r = runGroupby(keys, vals);   // warm-up
        double best = 1e30;
        for (int rep = 0; rep < 3; rep++) {
            r = Result{};                    // return the old result to the pool, untimed
            CHECK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            r = runGroupby(keys, vals);
            CHECK(cudaDeviceSynchronize());
            std::chrono::duration<double, std::milli> dt = std::chrono::steady_clock::now() - t0;
            best = std::min(best, dt.count());
        }

        cudf::column_view k = r.first->get_column(0).view();
        cudf::column_view c = r.second[0].results[0]->view();
        cudf::column_view s = r.second[0].results[1]->view();
        if (c.type().id() != cudf::type_id::INT32 || s.type().id() != cudf::type_id::INT64) {
            fprintf(stderr, "unexpected libcudf result types\n");
            return 1;
        }
        u64 groups = (u64)k.size();
        u64 cs[3];
        CHECK(cudaMemset(dCs, 0, sizeof(cs)));
        checksum<<<grid, BLOCK>>>(reinterpret_cast<const i64*>(k.data<int64_t>()), c.data<int32_t>(),
                                  reinterpret_cast<const i64*>(s.data<int64_t>()), groups, dCs);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(cs, dCs, sizeof(cs), cudaMemcpyDeviceToHost));

        bool ok = cs[2] == n;
        allOk &= ok;
        printf("K = %llu possible keys -> %llu groups   (checksums %016llx %016llx)\n",
               K, groups, cs[0], cs[1]);
        printf("  %-12s %9.2f ms %9.0f Mrows/s %7.0f GB/s   %s\n\n", "libcudf", best,
               n / (best * 1e3), n * 16.0 / (best * 1e6), ok ? "rows OK" : "WRONG ROW COUNT");
    }

    cudf::reset_current_device_resource();
    CHECK(cudaFree(dKeys)); CHECK(cudaFree(dVals)); CHECK(cudaFree(dCs));
    return allOk ? 0 : 1;
}

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {      // libcudf and RMM report errors (e.g. OOM) by throwing
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
