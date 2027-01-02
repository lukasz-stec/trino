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

import com.google.inject.Key;
import io.trino.Session;
import io.trino.execution.TaskManagerConfig;
import io.trino.testing.DistributedQueryRunner;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static bench.SqlTest.OUT;
import static io.trino.testing.TestingSession.testSessionBuilder;

/**
 * Whole SQL queries on a one-node Trino server with a table in memory: SqlBench rowsInMillions rounds.
 * cpu: Trino's defaults, cpu-raw: without partial aggregation, gpu: the GPU aggregation.
 * gpu-exchange: the same, but rows go through the exchange between stages, as in the cpu modes and as
 * needed with several nodes. gpu-partial: aggregated on the GPU before and after that exchange.
 * With -Dnodes=2 there are really two nodes (in this process, so they share the CPU and the GPU).
 * The nodes together have as many threads as Trino's defaults give one node on this computer.
 * Keys = 0: every row has its own key.
 * scan is the same query without the GROUP BY, i.e. what reading the table costs.
 */
public final class SqlBench
{
    private SqlBench() {}

    private static final String[] MODES = System.getProperty("modes", "cpu,cpu-raw,gpu,gpu-exchange,gpu-partial").split(",");

    private static final int NODES = Integer.getInteger("nodes", 1);
    private static final int WARMUP_ROUNDS = Integer.getInteger("warmup", 20);

    // Trino's defaults: twice the number of hardware threads, and the number of cores (a power of 2)
    private static final int WORKER_THREADS = 2 * Runtime.getRuntime().availableProcessors() / NODES;
    private static final int TASK_CONCURRENCY = Math.max(2, Integer.highestOneBit(Runtime.getRuntime().availableProcessors() / 2 / NODES));

    private record Run(double wall, double cpu, List<?> result) {}

    private static Session session(String mode)
    {
        return testSessionBuilder().setCatalog("memory").setSchema("default")
                .setSystemProperty("task_concurrency", "" + TASK_CONCURRENCY)
                .setSystemProperty("gpu_aggregation_enabled", "" + mode.startsWith("gpu"))
                .setSystemProperty("prefer_partial_aggregation", "" + !(mode.equals("cpu-raw") || mode.equals("gpu-exchange")))
                // more than 1: the planner adds the exchange between stages, even if there is only one node
                .setSystemProperty("cost_estimation_worker_count", "" + (NODES > 1 ? NODES : mode.startsWith("gpu-") ? 2 : 1))
                .build();
    }

    private static Run run(DistributedQueryRunner runner, String mode, String sql)
    {
        long start = System.nanoTime();
        var result = runner.executeWithPlan(session(mode), sql);
        double wall = System.nanoTime() - start;
        var stats = runner.getCoordinator().getQueryManager().getFullQueryInfo(result.queryId()).getQueryStats();
        return new Run(wall, stats.getTotalCpuTime().convertTo(java.util.concurrent.TimeUnit.NANOSECONDS).getValue(), result.result().getMaterializedRows());
    }

    private static double median(List<Double> values)
    {
        double[] sorted = values.stream().mapToDouble(x -> x).sorted().toArray();
        return sorted[sorted.length / 2];
    }

    public static void main(String[] args)
            throws Exception
    {
        long rows = Long.parseLong(args[0]) * 1_000_000;
        int rounds = Integer.parseInt(args[1]);
        long[] keys = Arrays.stream(System.getProperty("keys", "1000,100000,1000000,10000000,50000000,0").split(",")).mapToLong(Long::parseLong).toArray();
        System.setProperty("worker-threads", "" + WORKER_THREADS);
        try (DistributedQueryRunner runner = SqlTest.server(NODES - 1)) {
            int threads = runner.getCoordinator().getInstance(Key.get(TaskManagerConfig.class)).getMaxWorkerThreads();
            OUT.printf("settings per node: %d worker threads, task_concurrency %d%n", threads, TASK_CONCURRENCY);
            StringBuilder columns = new StringBuilder("random(BIGINT '1000000') v");
            for (long k : keys) {
                columns.append(k == 0 ? ", (x * 10000 + y) * 7919 k0" : ", random(BIGINT '" + k + "') k" + k);
            }
            long begin = System.nanoTime();
            runner.execute(session("cpu"), "CREATE TABLE r AS SELECT " + columns + " FROM UNNEST(sequence(1, " + rows / 10_000 + ")) a(x) CROSS JOIN UNNEST(sequence(1, 10000)) b(y)");
            OUT.printf(Locale.ROOT, "table of %d rows created in %.0f s%n", rows, (System.nanoTime() - begin) / 1e9);

            System.gc();   // otherwise the first collection moves the new table during a measurement, and stops all queries for 100-200 ms

            boolean warm = false;
            OUT.println("mode,keys,concurrent queries,ms,ns/row,CPU ns/row,runs (ms)");
            for (int concurrent : NODES > 1 ? new int[] {1} : new int[] {1, 4}) {
                for (long k : keys) {
                    if (concurrent > 1 && k != 100_000 && k != 1_000_000) {
                        continue;
                    }
                    String sql = "SELECT count(*), sum(c), sum(s), max(k) FROM (SELECT k" + k + " k, count(*) c, sum(v) s FROM r GROUP BY k" + k + ")";
                    List<?> expected = null;
                    List<List<Double>> walls = new ArrayList<>();
                    List<List<Double>> cpus = new ArrayList<>();
                    for (String mode : MODES) {
                        walls.add(new ArrayList<>());
                        cpus.add(new ArrayList<>());
                    }
                    // negative rounds: warm-up. Much more before the first measurement, until the JVM has compiled everything
                    for (int round = warm ? -1 : -WARMUP_ROUNDS; round < rounds; round++) {
                        for (int m = 0; m < MODES.length; m++) {
                            String mode = MODES[m];
                            long start = System.nanoTime();
                            List<Run> runs = new ArrayList<>();
                            try (ExecutorService executor = Executors.newFixedThreadPool(concurrent)) {
                                List<Future<Run>> futures = new ArrayList<>();
                                for (int i = 0; i < concurrent; i++) {
                                    futures.add(executor.submit(() -> run(runner, mode, sql)));
                                }
                                for (Future<Run> future : futures) {
                                    runs.add(future.get());
                                }
                            }
                            double wall = System.nanoTime() - start;
                            for (Run run : runs) {
                                expected = expected == null ? run.result : expected;
                                if (!run.result.equals(expected)) {
                                    throw new IllegalStateException("different results: " + run.result + " and " + expected);
                                }
                            }
                            if (round >= 0) {
                                walls.get(m).add(wall);
                                cpus.get(m).add(runs.stream().mapToDouble(Run::cpu).sum());
                            }
                        }
                    }
                    warm = true;
                    for (int m = 0; m < MODES.length; m++) {
                        double total = (double) rows * concurrent;
                        OUT.printf(Locale.ROOT, "%s,%d,%d,%.0f,%.2f,%.1f,%s%n", MODES[m], k, concurrent, median(walls.get(m)) / 1e6, median(walls.get(m)) / total, median(cpus.get(m)) / total,
                                Arrays.toString(walls.get(m).stream().mapToLong(w -> Math.round(w / 1e6)).toArray()).replace(", ", " "));
                    }
                }
            }
            List<Double> scan = new ArrayList<>();
            for (int round = 0; round <= rounds; round++) {
                scan.add(run(runner, "cpu", "SELECT count(*), sum(v), max(k" + keys[0] + ") FROM r").wall);
            }
            OUT.printf(Locale.ROOT, "scan,,1,%.0f,%.2f,,%n", median(scan) / 1e6, median(scan) / rows);
        }
        System.exit(0);
    }
}
