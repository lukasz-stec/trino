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

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static bench.SqlTest.OUT;

/** Queries that need more GPU memory than there is must fail, not harm others, and leave the GPU usable */
public final class GpuMemoryTest
{
    private GpuMemoryTest() {}

    public static void main(String[] args)
            throws Exception
    {
        System.setProperty("query-memory", "11GB");
        System.setProperty("table-memory", "4GB");
        boolean ok = true;
        try (var runner = SqlTest.server(0)) {
            var gpu = SqlTest.gpu(runner.getDefaultSession(), true);
            runner.execute(gpu, """
                    CREATE TABLE r AS SELECT random(BIGINT '90000000') k, IF(random(10) = 0, NULL, random(BIGINT '1000')) v
                    FROM UNNEST(sequence(1, 9000)) a(x) CROSS JOIN UNNEST(sequence(1, 10000)) b(y)
                    """);
            String sql = "SELECT count(*), sum(c), sum(s), sum(k) FROM (SELECT k, count(*) c, sum(v) s FROM r GROUP BY k)";
            String expected = runner.execute(SqlTest.gpu(gpu, false), sql).getMaterializedRows().toString();
            for (int concurrent : new int[] {1, 6, 1, 6, 1}) {
                List<Future<String>> queries = new ArrayList<>();
                int correct = 0;
                int noMemory = 0;
                try (ExecutorService executor = Executors.newFixedThreadPool(concurrent)) {
                    for (int i = 0; i < concurrent; i++) {
                        queries.add(executor.submit(() -> {
                            try {
                                return runner.execute(gpu, sql).getMaterializedRows().toString();
                            }
                            catch (RuntimeException e) {
                                return e.getMessage();
                            }
                        }));
                    }
                    for (Future<String> query : queries) {
                        if (query.get().equals(expected)) {
                            correct++;
                        }
                        else if (query.get().contains("not enough GPU memory")) {
                            noMemory++;
                        }
                        else {
                            OUT.println("FAIL " + query.get());
                        }
                    }
                }
                boolean pass = correct + noMemory == concurrent && (concurrent == 1 ? correct == 1 : noMemory > 0);
                ok &= pass;
                OUT.println((pass ? "PASS " : "FAIL ") + concurrent + " at a time: " + correct + " correct, " + noMemory + " out of GPU memory");
            }
            Thread.sleep(1000);
            boolean pass = GpuAggregation.openCount() == 0;
            ok &= pass;
            OUT.println((pass ? "PASS " : "FAIL ") + GpuAggregation.openCount() + " aggregations left in GPU memory");
        }
        OUT.println(ok ? "ALL PASSED" : "FAILED");
        System.exit(ok ? 0 : 1);
    }
}
