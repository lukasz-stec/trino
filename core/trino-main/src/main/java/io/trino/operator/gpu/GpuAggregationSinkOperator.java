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
package io.trino.operator.gpu;

import com.google.common.util.concurrent.ListenableFuture;
import io.trino.operator.DriverContext;
import io.trino.operator.Operator;
import io.trino.operator.OperatorContext;
import io.trino.operator.OperatorFactory;
import io.trino.operator.ReferenceCount;
import io.trino.spi.Page;
import io.trino.sql.planner.plan.PlanNodeId;

import static com.google.common.base.Preconditions.checkState;
import static com.google.common.util.concurrent.MoreExecutors.directExecutor;
import static java.util.Objects.requireNonNull;

/** Adds the pages of one driver to a GpuAggregation. Finishes without waiting for the result. */
public class GpuAggregationSinkOperator
        implements Operator
{
    public static class GpuAggregationSinkOperatorFactory
            implements OperatorFactory
    {
        private final int operatorId;
        private final PlanNodeId planNodeId;
        private final GpuAggregation aggregation;
        private final String name;
        private final ReferenceCount factories;
        private boolean closed;

        public GpuAggregationSinkOperatorFactory(int operatorId, PlanNodeId planNodeId, GpuAggregation aggregation, String name)
        {
            this(operatorId, planNodeId, aggregation, name, new ReferenceCount(1));
            factories.getFreeFuture().addListener(aggregation::noMoreSinks, directExecutor());
        }

        private GpuAggregationSinkOperatorFactory(int operatorId, PlanNodeId planNodeId, GpuAggregation aggregation, String name, ReferenceCount factories)
        {
            this.operatorId = operatorId;
            this.planNodeId = requireNonNull(planNodeId, "planNodeId is null");
            this.aggregation = requireNonNull(aggregation, "aggregation is null");
            this.name = requireNonNull(name, "name is null");
            this.factories = requireNonNull(factories, "factories is null");
        }

        @Override
        public Operator createOperator(DriverContext driverContext)
        {
            checkState(!closed, "Factory is already closed");
            OperatorContext operatorContext = driverContext.addOperatorContext(operatorId, planNodeId, name);
            return new GpuAggregationSinkOperator(operatorContext, aggregation.createSink());
        }

        @Override
        public void noMoreOperators()
        {
            checkState(!closed, "Factory is already closed");
            closed = true;
            factories.release();
        }

        @Override
        public OperatorFactory duplicate()
        {
            // Only below an outer join, whose unmatched rows come from an additional pipeline
            factories.retain();
            return new GpuAggregationSinkOperatorFactory(operatorId, planNodeId, aggregation, name, factories);
        }
    }

    private final OperatorContext operatorContext;
    private final GpuAggregation.Sink sink;
    private boolean finishing;
    private boolean finished;

    private GpuAggregationSinkOperator(OperatorContext operatorContext, GpuAggregation.Sink sink)
    {
        this.operatorContext = operatorContext;
        this.sink = sink;
    }

    @Override
    public OperatorContext getOperatorContext()
    {
        return operatorContext;
    }

    @Override
    public ListenableFuture<Void> isBlocked()
    {
        return sink.waitForSpace();
    }

    @Override
    public boolean needsInput()
    {
        return !finishing && sink.needsInput();
    }

    @Override
    public void addInput(Page page)
    {
        operatorContext.recordOutput(page.getSizeInBytes(), page.getPositionCount());
        sink.addPage(page);
    }

    @Override
    public Page getOutput()
    {
        // the last page may still be waiting for space
        if (finishing && !finished && sink.needsInput()) {
            finished = true;
            sink.finish();
        }
        return null;
    }

    @Override
    public void finish()
    {
        finishing = true;
        getOutput();
    }

    @Override
    public boolean isFinished()
    {
        return finished;
    }

    @Override
    public void close()
    {
        finishing = true;
        finished = true;
        sink.finish();
    }
}
