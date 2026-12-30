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

import static bench.SqlTest.OUT;

/** Prints the plans and GPU operators of queries on a one-node server: SqlExplain sql... */
public final class SqlExplain
{
    private SqlExplain() {}

    public static void main(String[] args)
            throws Exception
    {
        try (var runner = SqlTest.server(0)) {
            var session = SqlTest.gpu(runner.getDefaultSession(), true);
            runner.execute(session, "CREATE TABLE t AS SELECT custkey k, orderkey v, orderkey w FROM tpch.tiny.orders");
            for (String sql : args) {
                OUT.println("==== " + sql);
                OUT.println(runner.execute(session, "EXPLAIN (TYPE DISTRIBUTED) " + sql).getOnlyValue());
                var id = runner.executeWithPlan(session, sql).queryId();
                runner.getCoordinator().getQueryManager().getFullQueryInfo(id).getQueryStats().getOperatorSummaries().stream()
                        .filter(o -> o.getOperatorType().contains("Gpu"))
                        .forEach(o -> OUT.println("OPERATOR stage " + o.getStageId() + " pipeline " + o.getPipelineId() + " node " + o.getPlanNodeId() + " " + o.getOperatorType() + " drivers " + o.getTotalDrivers()));
            }
        }
        System.exit(0);
    }
}
