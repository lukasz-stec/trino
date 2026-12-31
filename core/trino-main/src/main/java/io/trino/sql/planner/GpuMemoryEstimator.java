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
package io.trino.sql.planner;

import io.trino.Session;
import io.trino.cost.StatsProvider;
import io.trino.sql.planner.optimizations.PlanNodeSearcher;
import io.trino.sql.planner.plan.AggregationNode;
import io.trino.sql.planner.plan.ExchangeNode;
import io.trino.sql.planner.plan.PlanNode;

import java.util.List;
import java.util.Optional;

import static io.trino.sql.planner.GpuAggregationSupport.isGpuAggregation;
import static io.trino.sql.planner.SystemPartitioningHandle.SINGLE_DISTRIBUTION;
import static io.trino.sql.planner.plan.AggregationNode.Step.PARTIAL;
import static io.trino.sql.planner.plan.ExchangeNode.Scope.LOCAL;
import static io.trino.sql.planner.plan.ExchangeNode.Type.REPARTITION;
import static java.lang.Double.isNaN;

/**
 * How much GPU memory a query is expected to need on a node, from the statistics of the tables. Rather
 * too much than too little: without statistics about the key, every row could be a group of its own.
 */
public final class GpuMemoryEstimator
{
    // Measured with the operator (chunks of 1M rows, buffers of 16M). Up to 1M groups there is only a hash table
    private static final long TABLE_GROUPS = 1_000_000;
    private static final double TABLE_BYTES = 0.25e9;
    private static final double BASE_BYTES = 0.9e9;
    private static final double BYTES_PER_GROUP = 75;
    // With null values there are two aggregations
    private static final double NULLS_BYTES_PER_GROUP = 118;
    private static final double CHUNK_BYTES = 0.14e9;
    // Estimates are inexact, and groups are not spread evenly over the nodes
    private static final double SAFETY = 1.25;

    private GpuMemoryEstimator() {}

    /** Bytes per node, 0 if the query does not use the GPU. Unknown: Long.MAX_VALUE */
    public static long estimate(Session session, PlanNode root, StatsProvider stats, int nodes)
    {
        return (long) bytes(session, root, stats, nodes, Double.POSITIVE_INFINITY);   // infinity becomes Long.MAX_VALUE
    }

    /**
     * The sum for all aggregations, because they can all be in memory at the same time.
     * finalGroups: if node is below a final step, its groups. Trino does not estimate those of a partial step.
     */
    private static double bytes(Session session, PlanNode node, StatsProvider stats, int nodes, double finalGroups)
    {
        double bytes = 0;
        if (node instanceof AggregationNode aggregation && isGpuAggregation(session, aggregation)) {
            // there cannot be more groups than rows. Below a final step, the rows before the partial step count
            double rows = aggregation.isGpuFinal() ?
                    partialSteps(aggregation).stream().mapToDouble(partial -> rows(partial.getSource(), stats)).sum() :
                    rows(aggregation.getSource(), stats);
            double groups = Math.min(rows(node, stats), rows);
            if (aggregation.getStep() == PARTIAL) {
                // every node can have all groups, but only has a part of the rows
                bytes = bytes(Math.min(Math.min(groups, finalGroups), rows / nodes), mayHaveNullValues(aggregation, stats));
                finalGroups = Double.POSITIVE_INFINITY;
            }
            else {
                bytes = bytes(isPartitionedBetweenNodes(aggregation.getSource()) ? groups / nodes : groups, mayHaveNullValues(aggregation, stats));
                finalGroups = aggregation.isGpuFinal() ? groups : Double.POSITIVE_INFINITY;
            }
        }
        for (PlanNode source : node.getSources()) {
            bytes += bytes(session, source, stats, nodes, finalGroups);
        }
        return bytes;
    }

    static double bytes(double groups, boolean nullValues)
    {
        groups *= SAFETY;
        if (groups <= TABLE_GROUPS) {
            return CHUNK_BYTES + TABLE_BYTES * (nullValues ? 2 : 1);
        }
        return CHUNK_BYTES + (nullValues ? 2 * BASE_BYTES + NULLS_BYTES_PER_GROUP * groups : BASE_BYTES + BYTES_PER_GROUP * groups);
    }

    /** Infinity if unknown */
    private static double rows(PlanNode node, StatsProvider stats)
    {
        double rows = stats.getStats(node).getOutputRowCount();
        return isNaN(rows) ? Double.POSITIVE_INFINITY : rows;
    }

    private static boolean isPartitionedBetweenNodes(PlanNode source)
    {
        while (source instanceof ExchangeNode exchange && exchange.getScope() == LOCAL && exchange.getSources().size() == 1) {
            source = exchange.getSources().getFirst();
        }
        return source instanceof ExchangeNode exchange && exchange.getScope() != LOCAL && exchange.getType() == REPARTITION &&
                !exchange.getPartitioningScheme().getPartitioning().getHandle().equals(SINGLE_DISTRIBUTION);
    }

    private static List<AggregationNode> partialSteps(AggregationNode gpuFinal)
    {
        return PlanNodeSearcher.searchFrom(gpuFinal.getSource())
                .where(node -> node instanceof AggregationNode aggregation && aggregation.getStep() == PARTIAL && GpuAggregationSupport.plan(aggregation).isPresent())
                .findAll().stream()
                .map(AggregationNode.class::cast)
                .toList();
    }

    private static boolean mayHaveNullValues(AggregationNode node, StatsProvider stats)
    {
        if (node.isGpuFinal()) {
            // partial results have no statistics, but nulls in them come from the input of the partial step
            return partialSteps(node).stream().anyMatch(partial -> mayHaveNullValues(partial, stats));
        }
        Optional<Symbol> value = GpuAggregationSupport.plan(node).orElseThrow().value();
        if (value.isEmpty()) {
            return false;
        }
        double nulls = stats.getStats(node.getSource()).getSymbolStatistics(value.get()).getNullsFraction();
        return isNaN(nulls) || nulls > 0;
    }
}
