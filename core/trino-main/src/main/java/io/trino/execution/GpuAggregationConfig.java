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
package io.trino.execution;

import io.airlift.configuration.Config;
import io.airlift.configuration.ConfigDescription;
import io.airlift.units.DataSize;
import jakarta.validation.constraints.NotNull;

import static io.airlift.units.DataSize.Unit.GIGABYTE;

public class GpuAggregationConfig
{
    private DataSize maxMemoryPerNode = DataSize.of(12, GIGABYTE);

    @NotNull
    public DataSize getMaxMemoryPerNode()
    {
        return maxMemoryPerNode;
    }

    @Config("gpu-aggregation.max-memory-per-node")
    @ConfigDescription("GPU memory of each node that queries can reserve. Should leave about 2GB of the GPU's memory free")
    public GpuAggregationConfig setMaxMemoryPerNode(DataSize maxMemoryPerNode)
    {
        this.maxMemoryPerNode = maxMemoryPerNode;
        return this;
    }
}
