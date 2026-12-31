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
import io.trino.execution.GpuMemoryAdmission;
import io.trino.operator.gpu.GpuAggregation;
import io.trino.spi.QueryId;
import io.trino.testing.DistributedQueryRunner;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.function.BooleanSupplier;

import static bench.SqlTest.OUT;

/**
 * Queries that together need more GPU memory than there is must wait for each other. If the admission
 * control lets too many start, some fail, but must not harm older ones, and leave the GPU usable.
 */
public final class GpuMemoryTest
{
    private static final String SQL = "SELECT count(*), sum(c), sum(s), sum(k) FROM (SELECT k, count(*) c, sum(v) s FROM r GROUP BY k)";
    private static boolean ok = true;

    private GpuMemoryTest() {}

    private static void check(boolean pass, String what)
    {
        ok &= pass;
        OUT.println((pass ? "PASS " : "FAIL ") + what);
    }

    private static void checkMemory()
    {
        check(GpuAggregation.unexpectedMemory() <= 0, "steps use at most the memory they announce: " + GpuAggregation.unexpectedMemory() + " bytes more");
    }

    private static boolean waitFor(BooleanSupplier condition)
            throws InterruptedException
    {
        for (int i = 0; i < 1000 && !condition.getAsBoolean(); i++) {
            Thread.sleep(10);
        }
        return condition.getAsBoolean();
    }

    private static DistributedQueryRunner server(String gpuMemory)
            throws Exception
    {
        System.setProperty("gpu-memory", gpuMemory);
        DistributedQueryRunner runner = SqlTest.server(0);
        runner.execute("""
                CREATE TABLE r AS SELECT random(BIGINT '90000000') k, IF(random(10) = 0, NULL, random(BIGINT '1000')) v
                FROM UNNEST(sequence(1, 9000)) a(x) CROSS JOIN UNNEST(sequence(1, 10000)) b(y)
                """);
        return runner;
    }

    private static List<Future<String>> start(ExecutorService executor, DistributedQueryRunner runner, int count)
    {
        var gpu = SqlTest.gpu(runner.getDefaultSession(), true);
        List<Future<String>> queries = new ArrayList<>();
        for (int i = 0; i < count; i++) {
            queries.add(executor.submit(() -> {
                try {
                    return runner.execute(gpu, SQL).getMaterializedRows().toString();
                }
                catch (RuntimeException e) {
                    return e.getMessage();
                }
            }));
        }
        return queries;
    }

    private static void run(DistributedQueryRunner runner, boolean admission, int concurrent, String expected)
            throws Exception
    {
        int correct = 0;
        int noMemory = 0;
        try (ExecutorService executor = Executors.newFixedThreadPool(concurrent)) {
            for (Future<String> query : start(executor, runner, concurrent)) {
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
        boolean pass = admission || concurrent == 1 ? correct == concurrent : correct + noMemory == concurrent && correct > 0;
        check(pass, (admission ? "" : "without admission control, ") + concurrent + " at a time: " + correct + " correct, " + noMemory + " out of GPU memory");
    }

    private static void testAdmission()
            throws Exception
    {
        try (var runner = server("12GB")) {
            GpuMemoryAdmission admission = runner.getCoordinator().getInstance(Key.get(GpuMemoryAdmission.class));
            var session = runner.getDefaultSession();
            String expected = runner.execute(SqlTest.gpu(session, false), SQL).getMaterializedRows().toString();
            check(admission.getAdmittedQueries() == 0 && admission.getReservedBytes() == 0, "queries without GPU aggregation reserve nothing");
            run(runner, true, 1, expected);
            run(runner, true, 6, expected);

            // cancel one that waits and the one that runs
            try (ExecutorService executor = Executors.newFixedThreadPool(4)) {
                List<Future<String>> queries = start(executor, runner, 3);
                check(waitFor(() -> admission.getWaitingQueries() == 2), "two of three queries wait");
                List<QueryId> waiting = new ArrayList<>();
                List<QueryId> running = new ArrayList<>();
                var manager = runner.getCoordinator().getQueryManager();
                // the first one has been admitted, but may not have started yet
                check(waitFor(() -> manager.getQueries().stream().anyMatch(query -> query.getState().toString().equals("RUNNING"))), "one query runs");
                for (var query : manager.getQueries()) {
                    if (!query.getState().isDone()) {
                        (query.getState().toString().equals("STARTING") ? waiting : running).add(query.getQueryId());
                    }
                }
                check(waiting.size() == 2 && running.size() == 1, "waiting queries are in state STARTING: " + waiting.size());
                manager.cancelQuery(waiting.getLast());
                check(waitFor(() -> admission.getWaitingQueries() == 1), "a waiting query can be cancelled");
                check(waitFor(() -> manager.getFullQueryInfo(waiting.getLast()).isFinalQueryInfo()), "a cancelled waiting query ends");
                manager.cancelQuery(running.getFirst());
                int correct = 0;
                for (Future<String> query : queries) {
                    correct += query.get().equals(expected) ? 1 : 0;
                }
                check(correct == 1, "the other waiting query runs after the running one was cancelled");
            }
            check(waitFor(() -> admission.getReservedBytes() == 0 && admission.getAdmittedQueries() == 0 && admission.getWaitingQueries() == 0), "nothing is reserved at the end");

            // with statistics the estimate is enough, and not far too much. Without them a query gets everything
            String custkey = "SELECT count(*), sum(c), sum(s) FROM (SELECT custkey k, count(*) c, sum(orderkey) s FROM tpch.sf1.orders GROUP BY custkey)";
            checkEstimate(runner, admission, 1.0, custkey);
            checkEstimate(runner, admission, 2.0, "SELECT count(*), sum(c), sum(s) FROM (SELECT orderkey k, count(*) c, sum(custkey) s FROM tpch.sf1.orders GROUP BY orderkey)");
            checkEstimate(runner, admission, 2.5, "SELECT count(*), sum(c), sum(s) FROM (SELECT orderkey k, count(*) c, sum(partkey) s FROM tpch.sf1.lineitem GROUP BY orderkey)");
            checkEstimate(runner, admission, 13, "SELECT count(*), sum(c), sum(s) FROM (SELECT orderkey k, count(*) c, sum(custkey) s FROM tpch.sf3.orders GROUP BY orderkey)");

            try (ExecutorService executor = Executors.newFixedThreadPool(4)) {
                List<Future<?>> queries = new ArrayList<>();
                for (int i = 0; i < 4; i++) {
                    queries.add(executor.submit(() -> runner.execute(SqlTest.gpu(session, true), custkey)));
                }
                check(waitFor(() -> admission.getAdmittedQueries() == 4), "4 small queries run at the same time");
                for (Future<?> query : queries) {
                    query.get();
                }
            }
        }
    }

    private static void checkEstimate(DistributedQueryRunner runner, GpuMemoryAdmission admission, double atMost, String sql)
            throws Exception
    {
        check(waitFor(() -> admission.getReservedBytes() == 0), "memory is released");
        GpuAggregation.peakMemory();
        try (ExecutorService executor = Executors.newSingleThreadExecutor()) {
            var query = executor.submit(() -> runner.execute(SqlTest.gpu(runner.getDefaultSession(), true), sql));
            long reserved = 0;
            while (!query.isDone()) {
                reserved = Math.max(reserved, admission.getReservedBytes());
                Thread.sleep(1);
            }
            query.get();
            long used = GpuAggregation.peakMemory();
            check(used > 0 && used <= reserved && reserved <= atMost * 1e9, String.format("reserved %.2f GB, used %.2f GB: %s", reserved / 1e9, used / 1e9, sql));
        }
    }

    public static void main(String[] args)
            throws Exception
    {
        System.setProperty("query-memory", "11GB");
        System.setProperty("table-memory", "4GB");
        if (args.length == 0 || args[0].equals("admission")) {
            testAdmission();
        }
        if (args.length == 0 || args[0].equals("none")) {
            // more than any query needs, so that none waits
            try (var runner = server("1TB")) {
                String expected = runner.execute(SqlTest.gpu(runner.getDefaultSession(), false), SQL).getMaterializedRows().toString();
                for (int concurrent : new int[] {1, 6, 1, 6, 1}) {
                    run(runner, false, concurrent, expected);
                }

                // more than fit, but not at the same moment: the later ones pause until the first has ended
                try (ExecutorService executor = Executors.newFixedThreadPool(3)) {
                    List<Future<String>> queries = new ArrayList<>();
                    int paused = 0;
                    for (int i = 0; i < 3; i++) {
                        queries.addAll(start(executor, runner, 1));
                        Thread.sleep(400);
                    }
                    while (queries.stream().anyMatch(query -> !query.isDone())) {
                        paused = Math.max(paused, GpuAggregation.pausedCount());
                        Thread.sleep(5);
                    }
                    int correct = 0;
                    for (Future<String> query : queries) {
                        correct += query.get().equals(expected) ? 1 : 0;
                    }
                    check(correct == 3 && paused > 0, "3 started one after another: " + correct + " correct, up to " + paused + " paused");
                }
            }
        }
        checkMemory();
        Thread.sleep(1000);
        check(GpuAggregation.openCount() == 0, GpuAggregation.openCount() + " aggregations left in GPU memory");
        OUT.println(ok ? "ALL PASSED" : "FAILED");
        System.exit(ok ? 0 : 1);
    }
}
