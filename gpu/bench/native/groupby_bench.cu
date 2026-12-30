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
// Group-by aggregation on 64-bit keys, in the spirit of Trino's BigintGroupByHash:
//
//     SELECT key, count(*), sum(value) FROM t GROUP BY key
//
// Variants:
//   sort         - CUB radix sort + run-length encode + reduce-by-key (no hash table; reference result)
//   hash basic   - open addressing, linear probing, separate arrays for key/count/sum (SoA),
//                  one atomicCAS per new key, two atomicAdds per row
//   hash AoS     - optimized for MANY groups: key/count/sum in one 32-byte slot (one memory
//                  sector per probe instead of three), plus warp-level pre-aggregation of
//                  duplicate keys with __match_any_sync before touching global memory
//   hash smem    - optimized for FEW groups: each block aggregates into a small hash table in
//                  shared memory, flushing to the global AoS table at the end; rows that do not
//                  fit fall through to the global table
//   hash part    - optimized for MANY groups: radix-partition the rows on the top bits of
//                  hash(key), so that each partition's groups fit in a shared-memory hash
//                  table; then one block aggregates each partition, no global table at all
//   hash auto    - picks hash smem or hash part from the number of groups (AUTO_SMEM_MAX_KEYS)
//   stream       - like hash auto, but the number of groups is NOT known and the rows arrive in
//                  pages: starts with hash smem, switches to hash part when its table fills up
//
// Every variant produces (key, count, sum) for each group. Results are compared through
// order-independent checksums against the sort variant. cudf/groupby_cudf.cu
// generates exactly the same data and prints the same checksums.
//
// Build:  ../build.sh
// Run:    gpu/target/bench/groupby_bench [rows_in_millions=100] [skew=1] [page_rows=1000000] [buffer_millions=128]
//         skew = 1 -> uniform keys; 2, 3, 4 ... -> increasingly skewed (a few very hot keys)
//         page_rows and buffer_millions (rows buffered after the switch) only affect stream

#include "groupby_common.cuh"

int main(int argc, char** argv) {
    u64 n  = (u64)((argc > 1 ? atof(argv[1]) : 100.0) * 1e6);
    int skew = argc > 2 ? atoi(argv[2]) : 1;
    if (n == 0 || n >= (1ULL << 31)) { fprintf(stderr, "rows must be between 1 and 2147 million\n"); return 1; }
    if (skew < 1) skew = 1;
    u64 pageRows   = argc > 3 ? (u64)atof(argv[3]) : 1000000;
    u64 bufferRows = (u64)((argc > 4 ? atof(argv[4]) : 128.0) * 1e6);
    if (pageRows == 0 || bufferRows == 0 || bufferRows >= (1ULL << 31)) {
        fprintf(stderr, "invalid page_rows or buffer_millions\n");
        return 1;
    }

    cudaDeviceProp prop;
    CHECK(cudaGetDeviceProperties(&prop, 0));
    int sms = prop.multiProcessorCount;
    int gridRows = sms * 8;
    printf("GPU: %s | %llu rows (%.1f GB of key+value input) | skew %d%s\n\n",
           prop.name, n, n * 16.0 / 1e9, skew, skew == 1 ? " (uniform)" : "");

    std::vector<u64> cards = {16, 1000, 100000, 1000000, 10000000, 50000000};

    u64 *dKeys, *dGroups, *dCs;
    i64 *dVals;
    CHECK(cudaMalloc(&dKeys, n * sizeof(u64)));
    CHECK(cudaMalloc(&dVals, n * sizeof(i64)));
    CHECK(cudaMalloc(&dGroups, sizeof(u64)));
    CHECK(cudaMalloc(&dCs, 3 * sizeof(u64)));
    int ni = (int)n;

    for (u64 K : cards) {
        if (K > n) continue;
        genData<<<gridRows, BLOCK>>>(dKeys, dVals, n, K, skew);
        CHECK(cudaGetLastError());

        u64 maxGroups = K;
        u64 *oKeys, *oCnt, *oSum;
        CHECK(cudaMalloc(&oKeys, maxGroups * sizeof(u64)));
        CHECK(cudaMalloc(&oCnt, maxGroups * sizeof(u64)));
        CHECK(cudaMalloc(&oSum, maxGroups * sizeof(u64)));

        // ---------------- sort (reference) ----------------
        u64 *sKeys, *uKeys; i64* sVals; int *runCnt, *numRuns;
        CHECK(cudaMalloc(&sKeys, n * sizeof(u64)));
        CHECK(cudaMalloc(&sVals, n * sizeof(i64)));
        CHECK(cudaMalloc(&uKeys, maxGroups * sizeof(u64)));
        CHECK(cudaMalloc(&runCnt, maxGroups * sizeof(int)));
        CHECK(cudaMalloc(&numRuns, sizeof(int)));
        const u64* sValsU = reinterpret_cast<const u64*>(sVals);
        size_t b1 = 0, b2 = 0, b3 = 0;
        CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b1, dKeys, sKeys, dVals, sVals, ni, 0, 63));
        CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b2, sKeys, oKeys, runCnt, numRuns, ni));
        CHECK(cub::DeviceReduce::ReduceByKey(nullptr, b3, sKeys, uKeys, sValsU, oSum, numRuns,
                                             cuda::std::plus<u64>{}, ni));
        size_t tempBytes = std::max({b1, b2, b3});
        void* dTemp;
        CHECK(cudaMalloc(&dTemp, tempBytes));

        auto runSort = [&] {
            size_t tb = tempBytes;
            CHECK(cub::DeviceRadixSort::SortPairs(dTemp, tb, dKeys, sKeys, dVals, sVals, ni, 0, 63));
            tb = tempBytes;
            CHECK(cub::DeviceRunLengthEncode::Encode(dTemp, tb, sKeys, oKeys, runCnt, numRuns, ni));
            tb = tempBytes;
            CHECK(cub::DeviceReduce::ReduceByKey(dTemp, tb, sKeys, uKeys, sValsU, oSum, numRuns,
                                                 cuda::std::plus<u64>{}, ni));
            widenCounts<<<sms * 4, BLOCK>>>(runCnt, oCnt, numRuns, dGroups);
        };
        float msSort = timeIt(runSort);
        Check ref = getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows);
        CHECK(cudaFree(sKeys)); CHECK(cudaFree(sVals)); CHECK(cudaFree(uKeys));
        CHECK(cudaFree(runCnt)); CHECK(cudaFree(numRuns)); CHECK(cudaFree(dTemp));

        printf("K = %llu possible keys -> %llu groups   (checksums %016llx %016llx)\n",
               K, ref.groups, ref.cs1, ref.cs2);
        printRow("sort (CUB)", msSort, n, ref, ref);

        u64 cap = nextPow2(std::max<u64>(2 * K, 1024));   // load factor <= 50%
        u64 mask = cap - 1;

        // ---------------- basic hash (SoA) ----------------
        {
            u64 *tKeys, *tCnt, *tSum;
            CHECK(cudaMalloc(&tKeys, cap * sizeof(u64)));
            CHECK(cudaMalloc(&tCnt, cap * sizeof(u64)));
            CHECK(cudaMalloc(&tSum, cap * sizeof(u64)));
            auto run = [&] {
                CHECK(cudaMemsetAsync(tKeys, 0xFF, cap * sizeof(u64)));   // EMPTY = all ones
                CHECK(cudaMemsetAsync(tCnt, 0, cap * sizeof(u64)));
                CHECK(cudaMemsetAsync(tSum, 0, cap * sizeof(u64)));
                CHECK(cudaMemsetAsync(dGroups, 0, sizeof(u64)));
                basicInsert<<<gridRows, BLOCK>>>(dKeys, dVals, n, tKeys, tCnt, tSum, mask);
                compactSoA<<<gridRows, BLOCK>>>(tKeys, tCnt, tSum, cap, oKeys, oCnt, oSum, dGroups);
            };
            float ms = timeIt(run);
            printRow("hash basic", ms, n, getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows), ref);
            CHECK(cudaFree(tKeys)); CHECK(cudaFree(tCnt)); CHECK(cudaFree(tSum));
        }

        // ---------------- AoS hash ----------------
        {
            Slot* t;
            CHECK(cudaMalloc(&t, cap * sizeof(Slot)));

            auto runAoS = [&] {
                initAoS<<<gridRows, BLOCK>>>(t, cap);
                CHECK(cudaMemsetAsync(dGroups, 0, sizeof(u64)));
                aosWarpInsert<<<gridRows, BLOCK>>>(dKeys, dVals, n, TableSink{t, mask});
                compactAoS<<<gridRows, BLOCK>>>(t, cap, oKeys, oCnt, oSum, dGroups);
            };
            float ms = timeIt(runAoS);
            printRow("hash AoS", ms, n, getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows), ref);
            CHECK(cudaFree(t));
        }

        const Input in{dKeys, dVals, n};
        const Output out{oKeys, oCnt, oSum, dGroups};
        auto benchSmem = [&](const char* name) {
            SmemAgg agg(K, sms);
            float ms = timeIt([&] { agg.run(in, out); });
            printRow(name, ms, n, getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows), ref);
        };
        auto benchPart = [&](const char* name) {
            PartAgg agg(K, n, sms);
            float ms = timeIt([&] { agg.run(in, out); });
            printRow(name, ms, n, getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows), ref);
            agg.reportDropped();
        };

        benchSmem("hash smem");
        benchPart("hash part");
        if (K <= AUTO_SMEM_MAX_KEYS) benchSmem("auto (smem)");
        else                         benchPart("auto (part)");

        {
            StreamAgg agg(sms, bufferRows);
            auto benchStream = [&](const char* name, u64 page) {
                u64 groups = 0;
                float ms = timeIt([&] {
                    agg.reset();
                    for (u64 i = 0; i < n; i += page) agg.addPage(dKeys + i, dVals + i, std::min(page, n - i));
                    groups = agg.finish(out, maxGroups);
                });
                if (groups > maxGroups) { fprintf(stderr, "stream: too many groups\n"); exit(1); }
                char note[96] = "  [stayed smem]";
                if (agg.switched())
                    snprintf(note, sizeof(note), "  [switched to part, %d merge(s), %llu hot chunks]",
                             agg.mergeCount(), agg.hotChunks());
                printRow(name, ms, n, getCheck(oKeys, oCnt, oSum, dGroups, dCs, gridRows), ref, note);
            };
            benchStream("stream 1page", n);
            benchStream("stream pages", pageRows);
        }
        devicePool.trim();

        CHECK(cudaFree(oKeys)); CHECK(cudaFree(oCnt)); CHECK(cudaFree(oSum));
        printf("\n");
    }

    CHECK(cudaFree(dKeys)); CHECK(cudaFree(dVals));
    CHECK(cudaFree(dGroups)); CHECK(cudaFree(dCs));
    return 0;
}
