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

import com.google.common.collect.ImmutableList;
import io.trino.Session;
import io.trino.operator.gpu.GpuAggregation.Output;
import io.trino.spi.function.CatalogSchemaFunctionName;
import io.trino.sql.ir.Reference;
import io.trino.sql.planner.plan.AggregationNode;
import io.trino.sql.planner.plan.AggregationNode.Aggregation;

import java.util.List;
import java.util.Optional;

import static com.google.common.collect.Iterables.getOnlyElement;
import static io.trino.SystemSessionProperties.isGpuAggregationEnabled;
import static io.trino.metadata.GlobalFunctionCatalog.isBuiltinFunctionName;
import static io.trino.spi.type.BigintType.BIGINT;
import static io.trino.sql.planner.plan.AggregationNode.Step.PARTIAL;
import static io.trino.sql.planner.plan.AggregationNode.Step.SINGLE;

/**
 * Which aggregations run on the GPU. All drivers of a task feed the same GPU aggregation, so such a
 * node needs no local exchange below it, and its output is not partitioned between drivers. A partial
 * aggregation is only used before an exchange between nodes: PARTIAL is one GPU aggregation per task
 * too, and so is FINAL, marked by AggregationNode.isGpuFinal().
 * <p>
 * The answer must be the same in every phase of planning: without a local exchange, the regular
 * operator would return a group once per driver. That is why it depends on nothing but the session
 * property and parts of the node that no optimizer changes after exchanges have been added.
 */
public final class GpuAggregationSupport
{
    /**
     * outputs: the key, then the aggregations in the order of the node.
     * countRows and countValues: FINAL step only, partial counts to merge. value is the partial sum then.
     */
    public record GpuAggregationPlan(Symbol key, Optional<Symbol> countRows, Optional<Symbol> countValues, Optional<Symbol> value, List<Output> outputs) {}

    private GpuAggregationSupport() {}

    public static boolean isGpuAggregation(Session session, AggregationNode node)
    {
        return node.isGpuFinal() || (isGpuAggregationEnabled(session) && plan(node).isPresent());
    }

    /** Merges the results of a partial step, which PushPartialAggregationThroughExchange has split from a supported aggregation */
    private static GpuAggregationPlan planFinal(AggregationNode node)
    {
        Optional<Symbol> countRows = Optional.empty();
        Optional<Symbol> countValues = Optional.empty();
        Optional<Symbol> sum = Optional.empty();
        ImmutableList.Builder<Output> outputs = ImmutableList.builder();
        outputs.add(Output.KEY);
        for (Aggregation aggregation : node.getAggregations().values()) {
            // If there are several of one kind they are equal, because there is only one argument
            Optional<Symbol> partial = Optional.of(Symbol.from(getOnlyElement(aggregation.getArguments())));
            if (aggregation.getResolvedFunction().signature().getArgumentTypes().isEmpty()) {
                countRows = partial;
                outputs.add(Output.COUNT_ROWS);
            }
            else if (aggregation.getResolvedFunction().signature().getName().functionName().equals("count")) {
                countValues = partial;
                outputs.add(Output.COUNT_VALUES);
            }
            else {
                sum = partial;
                outputs.add(Output.SUM);
            }
        }
        return new GpuAggregationPlan(getOnlyElement(node.getGroupingKeys()), countRows, countValues, sum, outputs.build());
    }

    /** GROUP BY one bigint with count(*), count(x) and sum(x) of the same bigint x */
    public static Optional<GpuAggregationPlan> plan(AggregationNode node)
    {
        if (node.isGpuFinal()) {
            return Optional.of(planFinal(node));
        }
        // SINGLE and PARTIAL have the same input, and also the same output: the partial results of count and sum are bigints
        if ((node.getStep() != SINGLE && node.getStep() != PARTIAL) || node.getGroupingSetCount() != 1 || !node.getGlobalGroupingSets().isEmpty() || node.getGroupIdSymbol().isPresent()) {
            return Optional.empty();
        }
        if (node.getGroupingKeys().size() != 1 || !getOnlyElement(node.getGroupingKeys()).type().equals(BIGINT)) {
            return Optional.empty();
        }

        Optional<Symbol> value = Optional.empty();
        ImmutableList.Builder<Output> outputs = ImmutableList.builder();
        outputs.add(Output.KEY);
        for (Aggregation aggregation : node.getAggregations().values()) {
            if (aggregation.isDistinct() || aggregation.getFilter().isPresent() || aggregation.getMask().isPresent() || aggregation.getOrderingScheme().isPresent()) {
                return Optional.empty();
            }
            CatalogSchemaFunctionName name = aggregation.getResolvedFunction().signature().getName();
            if (!isBuiltinFunctionName(name)) {
                return Optional.empty();
            }
            boolean count = name.functionName().equals("count");
            if (count && aggregation.getArguments().isEmpty()) {
                outputs.add(Output.COUNT_ROWS);
                continue;
            }
            if (!count && !name.functionName().equals("sum")) {
                return Optional.empty();
            }
            if (aggregation.getArguments().size() != 1 || !(aggregation.getArguments().getFirst() instanceof Reference reference) || !reference.type().equals(BIGINT)) {
                return Optional.empty();
            }
            Symbol argument = Symbol.from(reference);
            if (value.isPresent() && !value.get().equals(argument)) {
                return Optional.empty();
            }
            value = Optional.of(argument);
            outputs.add(count ? Output.COUNT_VALUES : Output.SUM);
        }
        return Optional.of(new GpuAggregationPlan(getOnlyElement(node.getGroupingKeys()), Optional.empty(), Optional.empty(), value, outputs.build()));
    }
}
