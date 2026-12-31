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

import com.google.common.util.concurrent.ListenableFuture;
import com.google.common.util.concurrent.SettableFuture;
import com.google.errorprone.annotations.ThreadSafe;
import com.google.errorprone.annotations.concurrent.GuardedBy;
import com.google.inject.Inject;
import io.trino.spi.QueryId;
import org.weakref.jmx.Managed;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.util.concurrent.Futures.immediateVoidFuture;

/**
 * Lets queries wait until there is enough GPU memory for them, instead of failing when it runs out.
 * <p>
 * A query reserves the memory it is expected to need on a node (GpuMemoryEstimator) before any of its
 * tasks start, on all nodes at once, and keeps it until all of them have ended. Therefore a waiting query
 * holds no GPU memory, and queries cannot wait for each other in a circle, which could happen if every
 * node decided on its own. Strictly first come, first served: otherwise small queries could keep a large
 * one waiting forever.
 * <p>
 * This is only an estimate: a query that needs more than it has reserved can still run out of memory.
 */
@ThreadSafe
public class GpuMemoryAdmission
{
    private record Waiting(long bytes, SettableFuture<Void> admitted) {}

    private final long capacity;
    @GuardedBy("this")
    private long reserved;
    @GuardedBy("this")
    private final Map<QueryId, Long> reservations = new HashMap<>();
    @GuardedBy("this")
    private final LinkedHashMap<QueryId, Waiting> queue = new LinkedHashMap<>();

    @Inject
    public GpuMemoryAdmission(GpuAggregationConfig config)
    {
        this(config.getMaxMemoryPerNode().toBytes());
    }

    public GpuMemoryAdmission(long capacity)
    {
        checkArgument(capacity > 0, "capacity is not positive");
        this.capacity = capacity;
    }

    /** Done when the query can start. A query that is expected to need more than there is gets everything */
    public synchronized ListenableFuture<Void> reserve(QueryId query, long bytes)
    {
        checkArgument(bytes > 0, "bytes is not positive");
        checkState(!reservations.containsKey(query) && !queue.containsKey(query), "query has already reserved GPU memory: %s", query);
        bytes = Math.min(bytes, capacity);
        if (queue.isEmpty() && bytes <= capacity - reserved) {
            reservations.put(query, bytes);
            reserved += bytes;
            return immediateVoidFuture();
        }
        SettableFuture<Void> admitted = SettableFuture.create();
        queue.put(query, new Waiting(bytes, admitted));
        return admitted;
    }

    /** Returns whether the query was still waiting. Its future is never completed then */
    public boolean stopWaiting(QueryId query)
    {
        synchronized (this) {
            if (queue.remove(query) == null) {
                return false;
            }
        }
        admitWaiting();   // the next ones may be smaller
        return true;
    }

    /** Can be called repeatedly */
    public void release(QueryId query)
    {
        synchronized (this) {
            Long bytes = reservations.remove(query);
            if (bytes == null) {
                return;
            }
            reserved -= bytes;
        }
        admitWaiting();
    }

    private void admitWaiting()
    {
        List<SettableFuture<Void>> admitted = new ArrayList<>();
        synchronized (this) {
            while (!queue.isEmpty()) {
                Map.Entry<QueryId, Waiting> first = queue.firstEntry();
                long bytes = first.getValue().bytes();
                if (bytes > capacity - reserved) {
                    break;
                }
                queue.pollFirstEntry();
                reservations.put(first.getKey(), bytes);
                reserved += bytes;
                admitted.add(first.getValue().admitted());
            }
        }
        // not while holding the lock, because this calls listeners
        admitted.forEach(future -> future.set(null));
    }

    @Managed
    public long getCapacityBytes()
    {
        return capacity;
    }

    @Managed
    public synchronized long getReservedBytes()
    {
        return reserved;
    }

    @Managed
    public synchronized int getAdmittedQueries()
    {
        return reservations.size();
    }

    @Managed
    public synchronized int getWaitingQueries()
    {
        return queue.size();
    }
}
