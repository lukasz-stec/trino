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

import io.trino.Session;
import io.trino.operator.gpu.GpuAggregation;
import io.trino.plugin.memory.MemoryPlugin;
import io.trino.plugin.tpch.TpchPlugin;
import io.trino.spi.QueryId;
import io.trino.testing.DistributedQueryRunner;
import io.trino.testing.MaterializedResult;

import java.io.PrintStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.locks.LockSupport;
import java.util.concurrent.atomic.AtomicInteger;

import static io.trino.testing.TestingSession.testSessionBuilder;
import static java.util.concurrent.TimeUnit.SECONDS;

/** Runs queries on a Trino server with GPU aggregation on and off, and compares the results */
public final class SqlTest
{
    static final PrintStream OUT = System.err;   // the server redirects System.err to its log

    private SqlTest() {}

    /**
     * The test server uses few threads and small buffers, e.g. 4 worker threads, no matter how many cores there are.
     * With -Dworker-threads, it has that many, and for the rest the defaults of a real server.
     */
    private static Map<String, String> productionSettings()
    {
        String threads = System.getProperty("worker-threads");
        return threads == null ? Map.of() : Map.of(
                "task.max-worker-threads", threads,
                "task.http-response-threads", "100",
                "exchange.client-threads", "25",
                "exchange.page-buffer-client.max-callback-threads", "25",
                "exchange.max-buffer-size", "32MB");
    }

    static DistributedQueryRunner server(int workers)
            throws Exception
    {
        DistributedQueryRunner runner = DistributedQueryRunner.builder(testSessionBuilder().setCatalog("memory").setSchema("default").setSystemProperty("task_concurrency", "8").build())
                .setWorkerCount(workers)   // besides the coordinator, which also works
                .addExtraProperty("query.max-memory-per-node", System.getProperty("query-memory", "3GB"))
                .addExtraProperty("query.max-memory", "50GB")
                .addExtraProperty("gpu-aggregation.max-memory-per-node", System.getProperty("gpu-memory", "12GB"))
                .addExtraProperty("memory.heap-headroom-per-node", "1GB")
                .addExtraProperties(Boolean.getBoolean("v2") ? Map.of("experimental.v2-execution-enabled", "true", "experimental.thread-per-driver-scheduler-enabled", "true") : Map.of())
                .addExtraProperties(productionSettings())
                .build();
        runner.installPlugin(new MemoryPlugin());
        runner.createCatalog("memory", "memory", Map.of("memory.max-data-per-node", System.getProperty("table-memory", "3GB"), "memory.splits-per-node", "16"));
        runner.installPlugin(new TpchPlugin());
        runner.createCatalog("tpch", "tpch", Map.of("tpch.splits-per-node", "8"));
        return runner;
    }

    static Session gpu(Session session, boolean enabled)
    {
        return Session.builder(session).setSystemProperty("gpu_aggregation_enabled", "" + enabled).build();
    }

    private static Map<Object, Integer> rows(MaterializedResult result)
    {
        Map<Object, Integer> rows = new HashMap<>();
        result.getMaterializedRows().forEach(row -> rows.merge(row, 1, Integer::sum));
        return rows;
    }

    static long gpuOperators(DistributedQueryRunner runner, QueryId id)
    {
        return runner.getCoordinator().getQueryManager().getFullQueryInfo(id).getQueryStats().getOperatorSummaries().stream()
                
                .filter(operator -> operator.getOperatorType().startsWith("GpuAggregationSink"))
                .map(operator -> operator.getStageId() + "." + operator.getPlanNodeId()).distinct().count();
    }

    private static final long START = System.nanoTime();
    private static int failures;

    /** gpuNodes: how many aggregations have to run on the GPU */
    private static void check(DistributedQueryRunner runner, int gpuNodes, String sql)
    {
        String outcome;
        try {
            var expected = rows(runner.execute(gpu(runner.getDefaultSession(), false), sql));
            var actual = runner.executeWithPlan(gpu(runner.getDefaultSession(), true), sql);
            long used = gpuOperators(runner, actual.queryId());
            outcome = !rows(actual.result()).equals(expected) ? "FAIL different result" : used != gpuNodes ? "FAIL " + used + " GPU aggregations instead of " + gpuNodes : "PASS";
            outcome += " (" + expected.size() + " rows, " + used + " on GPU)";
        }
        catch (Throwable e) {
            outcome = "FAIL " + e;
        }
        if (outcome.startsWith("FAIL")) {
            failures++;
        }
        OUT.println(outcome + ": " + sql + "  [" + (System.nanoTime() - START) / 1_000_000_000 + " s]");
    }

    private static void result(boolean ok, String name)
    {
        failures += ok ? 0 : 1;
        OUT.println((ok ? "PASS " : "FAIL ") + name);
    }

    private static void checkFails(DistributedQueryRunner runner, String message, String sql)
    {
        String outcome = "FAIL no error";
        try {
            runner.execute(gpu(runner.getDefaultSession(), true), sql);
        }
        catch (RuntimeException e) {
            outcome = e.getMessage().contains(message) ? "PASS fails with '" + e.getMessage() + "'" : "FAIL " + e;
        }
        if (outcome.startsWith("FAIL")) {
            failures++;
        }
        OUT.println(outcome + ": " + sql + "  [" + (System.nanoTime() - START) / 1_000_000_000 + " s]");
    }

    public static void main(String[] args)
            throws Exception
    {
        int workers = args.length > 0 ? Integer.parseInt(args[0]) : 0;
        AtomicInteger mostPaused = new AtomicInteger();
        if (Long.getLong("gpu.max-memory") != null) {
            Thread.ofPlatform().daemon().start(() -> {
                while (true) {
                    mostPaused.accumulateAndGet(GpuAggregation.pausedCount(), Math::max);
                    LockSupport.parkNanos(2_000_000);
                }
            });
        }
        try (DistributedQueryRunner runner = server(workers)) {
            Session cpu = gpu(runner.getDefaultSession(), false);
            // 2M rows, 300K keys, some null keys and values, and the key -1
            runner.execute(cpu, """
                    CREATE TABLE t AS
                    SELECT CASE WHEN x % 101 = 0 THEN NULL WHEN x % 103 = 0 THEN -1 ELSE (x * 7919) % 300007 END k,
                           IF(x % 13 = 0 OR (x * 7919) % 300007 < 50, NULL, x % 1000 - 300) v, x w, CAST(x % 50 AS varchar) s
                    FROM (SELECT a.n * 1000 + b.n x FROM UNNEST(sequence(0, 1999)) a(n) CROSS JOIN UNNEST(sequence(0, 999)) b(n))
                    """);
            runner.execute(cpu, "CREATE TABLE big AS SELECT w % 1000 k, IF(w % 2 = 0, 1, -1) * (9223372036854775807 - w) v FROM t WHERE w < 100000");

            check(runner, 1, "SELECT k, count(*), count(v), sum(v) FROM t GROUP BY k");
            check(runner, 1, "SELECT sum(v), k FROM t GROUP BY k");
            check(runner, 1, "SELECT k, count(*) FROM t GROUP BY k");
            check(runner, 1, "SELECT DISTINCT k FROM t");
            check(runner, 1, "SELECT k, sum(k) FROM t GROUP BY k");
            check(runner, 1, "SELECT k, sum(v) FROM t WHERE k IS NOT NULL AND v IS NOT NULL GROUP BY k");
            check(runner, 1, "SELECT k, sum(v) FROM t WHERE w < 0 GROUP BY k");
            check(runner, 1, "SELECT k + 1, sum(v * 2) + 1 FROM t GROUP BY k + 1 HAVING count(*) > 6");
            check(runner, 1, "SELECT k, sum(w) s FROM t GROUP BY k ORDER BY s DESC, k LIMIT 100");
            // any 100 groups are right, but they must be complete
            check(runner, 2, "SELECT count(*) FROM (SELECT k, count(*) c, sum(w) s FROM t WHERE k IS NOT NULL GROUP BY k LIMIT 100) a JOIN (SELECT k, count(*) c, sum(w) s FROM t GROUP BY k) b ON a.k = b.k AND a.c = b.c AND a.s = b.s");
            check(runner, 1, "SELECT count(*), sum(c), sum(s) FROM (SELECT k, count(*) c, sum(v) s FROM t GROUP BY k)");
            check(runner, 1, "SELECT custkey, count(*), sum(orderkey) FROM tpch.sf1.orders GROUP BY custkey");
            check(runner, 1, "SELECT orderkey, sum(partkey) FROM tpch.tiny.lineitem GROUP BY orderkey");
            // the input or a later step is partitioned by the same key
            check(runner, 2, "SELECT k, sum(c) FROM (SELECT k, count(*) c FROM t GROUP BY k) GROUP BY k");
            check(runner, 2, "SELECT k, max(c), count(*) FROM (SELECT k, count(*) c FROM (SELECT DISTINCT k, w FROM t) GROUP BY k UNION ALL SELECT k, sum(v) FROM t GROUP BY k) GROUP BY k");
            check(runner, 2, "SELECT a.k, a.c, b.s FROM (SELECT k, count(*) c FROM t GROUP BY k) a JOIN (SELECT k, sum(v) s FROM t GROUP BY k) b ON a.k = b.k");
            check(runner, 2, /* max(w) is not used, which leaves a DISTINCT */ "SELECT a.k, count(*), sum(a.v) FROM t a JOIN (SELECT k, max(w) m FROM t GROUP BY k) b ON a.k = b.k GROUP BY a.k");
            check(runner, 1, "SELECT o.custkey, count(*), sum(l.partkey) FROM tpch.tiny.orders o JOIN tpch.tiny.lineitem l ON o.orderkey = l.orderkey GROUP BY o.custkey");
            check(runner, 1, "SELECT c, count(*) FROM (SELECT k, count(*) c FROM t GROUP BY k) GROUP BY c, 1 + c");
            check(runner, 1, "SELECT k, c, rank() OVER (PARTITION BY k ORDER BY c) FROM (SELECT k, count(*) c FROM t GROUP BY k)");
            // additional pipelines below the aggregation
            check(runner, 1, "SELECT c.custkey, count(o.orderkey), sum(o.orderkey) FROM tpch.tiny.orders o RIGHT JOIN tpch.tiny.customer c ON o.custkey = c.custkey GROUP BY c.custkey");
            check(runner, 1, "SELECT x, count(*), sum(y) FROM (SELECT o.custkey x, c.nationkey y FROM tpch.tiny.orders o FULL JOIN tpch.tiny.customer c ON o.custkey = c.custkey) GROUP BY x");
            check(runner, 1, "SELECT k, sum(v) FROM (SELECT k, v FROM t UNION ALL SELECT custkey, orderkey FROM tpch.tiny.orders UNION ALL VALUES (BIGINT '-1', BIGINT '5')) GROUP BY k");
            check(runner, 1, "SELECT k, count(*) FROM (SELECT * FROM t ORDER BY w LIMIT 1000) GROUP BY k");
            check(runner, 1, "SELECT (SELECT count(*) FROM (SELECT DISTINCT k FROM t)), count(*) FROM t");
            // not supported: must not use the GPU
            check(runner, 0, "SELECT s, count(*), sum(v) FROM t GROUP BY s");
            check(runner, 0, "SELECT k, sum(v), sum(w) FROM t GROUP BY k");
            check(runner, 0, "SELECT k, avg(v), count(*) FROM t GROUP BY k");
            check(runner, 0, "SELECT k, count(*) FILTER (WHERE v > 0) FROM t GROUP BY k");
            check(runner, 0, "SELECT k, sum(v) FROM t GROUP BY ROLLUP (k)");
            check(runner, 0, "SELECT sum(v), count(*) FROM t");
            check(runner, 0, "SELECT k, s, count(*) FROM t GROUP BY k, s");
            check(runner, 0, "SELECT k, sum(CAST(v AS double)), sum(CAST(v AS decimal(18, 2))) FROM t GROUP BY k");

            check(runner, 1, "SELECT k, count(abs(v)), count(*) FROM big GROUP BY k");   // the sum would overflow
            checkFails(runner, "overflow", "SELECT k, sum(abs(v)) FROM big GROUP BY k");
            checkFails(runner, "Division by zero", "SELECT k, sum(100 / (w - 1500000)) FROM t GROUP BY k");
            for (int i = 0; i < 5; i++) {   // the query ends before the aggregation is read completely
                runner.execute(gpu(cpu, true), "SELECT k, count(*) FROM t GROUP BY k LIMIT 3");
            }
            check(runner, 1, "SELECT k, count(*), count(v), sum(v) FROM t GROUP BY k");

            if (workers > 0) {   // as if the other nodes had been added after planning
                Session oneNode = Session.builder(gpu(cpu, true)).setSystemProperty("cost_estimation_worker_count", "1").build();
                try {
                    runner.execute(oneNode, "SELECT k, sum(v) FROM t GROUP BY k");
                    result(false, "planned for one node, running on several");
                }
                catch (RuntimeException e) {
                    result(e.getMessage().contains("a node has been added"), "planned for one node, running on several: " + e.getMessage());
                }
            }

            // rows are only partitioned if there is more than one node
            String plan = (String) runner.execute(gpu(cpu, true), "EXPLAIN (TYPE DISTRIBUTED) SELECT k, sum(v) FROM t GROUP BY k").getOnlyValue();
            boolean several = workers > 0;   // then each node aggregates before the exchange
            result(plan.contains("[HASH]") == several && plan.contains("PARTIAL") == several && plan.contains("FINAL") == several && !plan.contains("LocalExchange"), "exchanges in the plan");

            if (!several) {   // two steps on one node, so that it has enough rows to notice that partial aggregation is useless
                String unique = """
                        SELECT count(*), sum(c), sum(cv), sum(s), sum(k % 1000 * (s + 7 * cv)) FROM (
                            SELECT w * 8 + n k, count(*) c, count(v) cv, sum(v) s FROM t CROSS JOIN UNNEST(sequence(0, 7)) u(n) GROUP BY w * 8 + n)
                        """;
                Session twoSteps = Session.builder(gpu(cpu, true)).setSystemProperty("cost_estimation_worker_count", "2").build();
                long passed = GpuAggregation.passedRows();
                boolean same = rows(runner.execute(twoSteps, unique)).equals(rows(runner.execute(cpu, unique)));
                passed = GpuAggregation.passedRows() - passed;
                result(same && passed > 0, passed + " of 16000000 unique rows passed on without aggregating them");
            }

            try (ExecutorService executor = Executors.newFixedThreadPool(12)) {
                String slow = "SELECT k, sum(v) FROM t CROSS JOIN UNNEST(sequence(1, 1000)) GROUP BY k";
                Future<?> cancelled = executor.submit(() -> runner.execute(gpu(cpu, true), slow));
                Thread.sleep(3000);
                var queries = runner.getCoordinator().getQueryManager();
                var id = queries.getQueries().stream().filter(q -> q.getQuery().equals(slow)).findFirst().orElseThrow().getQueryId();
                long open = GpuAggregation.openCount();
                queries.cancelQuery(id);
                boolean failed = false;
                try {
                    cancelled.get(20, SECONDS);
                }
                catch (ExecutionException e) {
                    failed = e.getCause().getMessage().contains("cancel");
                }
                result(open > 0 && failed, "cancel a running query");

                String[] sqls = {
                        "SELECT k, count(*), count(v), sum(v) FROM t GROUP BY k",
                        "SELECT custkey, count(*), sum(orderkey) FROM tpch.sf1.orders GROUP BY custkey",
                        "SELECT k, sum(c) FROM (SELECT k, count(*) c FROM t GROUP BY k) GROUP BY k",
                        "SELECT w % 2000003, count(*), sum(w) FROM t GROUP BY 1"};
                AtomicInteger noMemory = new AtomicInteger();
                List<Future<Boolean>> running = new ArrayList<>();
                List<Map<Object, Integer>> expected = new ArrayList<>();
                for (String sql : sqls) {
                    expected.add(rows(runner.execute(cpu, sql)));
                }
                for (int i = 0; i < 36; i++) {
                    int query = i % sqls.length;
                    running.add(executor.submit(() -> {
                        try {
                            return rows(runner.execute(gpu(cpu, true), sqls[query])).equals(expected.get(query));
                        }
                        catch (RuntimeException e) {
                            // allowed if there is very little memory
                            if (Long.getLong("gpu.max-memory") == null || !e.getMessage().contains("not enough GPU memory")) {
                                throw e;
                            }
                            noMemory.incrementAndGet();
                            return true;
                        }
                    }));
                }
                int wrong = 0;
                for (Future<Boolean> future : running) {
                    wrong += future.get() ? 0 : 1;
                }
                OUT.println((wrong == 0 ? "PASS" : "FAIL " + wrong + " of") + " 36 queries, 12 at a time" + (noMemory.get() > 0 ? ", " + noMemory + " out of GPU memory" : ""));
                failures += wrong;
            }
        }
        for (int i = 0; i < 50 && GpuAggregation.openCount() > 0; i++) {
            Thread.sleep(100);
        }
        result(GpuAggregation.openCount() == 0, GpuAggregation.openCount() + " aggregations left in GPU memory");
        result(GpuAggregation.unexpectedMemory() <= 0, "steps use at most the memory they announce: " + GpuAggregation.unexpectedMemory() + " bytes more");
        if (Long.getLong("gpu.max-memory") != null) {
            result(mostPaused.get() > 0, "aggregations wait for memory: up to " + mostPaused.get());
        }
        OUT.println(failures == 0 ? "ALL PASSED" : failures + " FAILED");
        System.exit(failures == 0 ? 0 : 1);
    }
}
