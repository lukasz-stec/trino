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

import java.time.Duration;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.List;
import java.util.function.Consumer;
import java.util.function.LongSupplier;

/**
 * Decides before every step of an aggregation (adding a chunk, finishing) whether there is enough GPU
 * memory for it. If not, the aggregation pauses until others have released theirs.
 * <p>
 * Older queries come first: while one of them is paused, younger ones only run steps that need no
 * memory, or that finish an aggregation, after which its memory is released soonest. All nodes have the same order, so that queries cannot block each other on different nodes
 * forever. If only younger queries are in the way of the oldest paused one, and they are paused too, it
 * goes on, because it often needs less than it could need. If memory really runs out then, the youngest
 * ones are dropped, i.e. fail. They also fail if they are not paused but do not end within some time.
 * <p>
 * Not thread-safe: everything runs on the GPU thread.
 */
final class GpuMemoryGate
{
    interface Timer
    {
        void schedule(Runnable task, Duration delay);
    }

    interface Reclaimer
    {
        /** Runs the step. If memory runs out, drops victims, the first ones first, and returns them */
        List<Client> run(Runnable step, List<Client> victims);
    }

    private final LongSupplier available;
    private final Reclaimer reclaimer;
    private final LongSupplier nanoTime;
    private final Timer timer;
    private final Duration patience;

    // Oldest first
    private final List<Client> clients = new ArrayList<>();
    private long sequence;
    private boolean running;

    // The oldest paused client, while only younger ones are in its way
    private Client impatient;
    private long impatientSince;

    /** patience: how long the oldest paused query waits for younger ones that are not paused */
    GpuMemoryGate(LongSupplier available, Reclaimer reclaimer, LongSupplier nanoTime, Timer timer, Duration patience)
    {
        this.available = available;
        this.reclaimer = reclaimer;
        this.nanoTime = nanoTime;
        this.timer = timer;
        this.patience = patience;
    }

    private record Step(LongSupplier need, Runnable run, Runnable otherwise, boolean last) {}

    /** An aggregation */
    static final class Client
    {
        private final String query;
        private final Object owner;
        private final Consumer<String> fail;
        private final Deque<Step> steps = new ArrayDeque<>();
        private long sequence;
        private boolean registered;
        private boolean released;
        private boolean holdsMemory;
        private boolean failed;

        /** query: IDs of older queries sort first. fail: called at most once, if an older query needs the memory */
        Client(String query, Object owner, Consumer<String> fail)
        {
            this.query = query;
            this.owner = owner;
            this.fail = fail;
        }

        Object owner()
        {
            return owner;
        }
    }

    /**
     * Runs the step now or later, after the previous ones of this client.
     *
     * @param need at most this much memory is allocated
     * @param otherwise run instead if there is not enough memory now, null: wait
     * @param last whether this finishes the aggregation
     */
    void submit(Client client, LongSupplier need, Runnable run, Runnable otherwise, boolean last)
    {
        if (client.released) {
            return;
        }
        if (!client.registered) {
            client.registered = true;
            client.sequence = sequence++;
            clients.add(client);
            clients.sort(Comparator.<Client, String>comparing(c -> c.query).thenComparing(c -> c.sequence));
        }
        client.steps.add(new Step(need, run, otherwise, last));
        runSteps();
    }

    /** All memory of the client is free, and its remaining steps are not needed any more */
    void release(Client client)
    {
        client.released = true;
        client.steps.clear();
        client.holdsMemory = false;
        clients.remove(client);
        runSteps();
    }

    int paused()
    {
        return (int) clients.stream().filter(client -> !client.steps.isEmpty()).count();
    }

    private void runSteps()
    {
        if (running) {
            return;   // called by a step
        }
        running = true;
        try {
            Client first;
            do {
                first = runWhatFits();
            }
            while (first != null && makeRoom(first));
            if (first == null) {
                impatient = null;
            }
        }
        finally {
            running = false;
        }
    }

    /** Returns the oldest client that has to wait */
    private Client runWhatFits()
    {
        Client first = null;
        for (Client client : List.copyOf(clients)) {
            while (!client.steps.isEmpty()) {
                Step step = client.steps.getFirst();
                long need = step.need().getAsLong();
                if (need > 0 && ((first != null && !step.last()) || need > available.getAsLong())) {
                    if (step.otherwise() == null) {
                        first = first == null ? client : first;
                        break;
                    }
                    client.steps.removeFirst();
                    step.otherwise().run();
                    continue;
                }
                client.steps.removeFirst();
                client.holdsMemory |= need > 0;
                step.run().run();
            }
        }
        return first;
    }

    /** Returns whether something has changed */
    private boolean makeRoom(Client first)
    {
        List<Client> others = clients.stream()
                .filter(client -> client.holdsMemory && !client.query.equals(first.query))
                .toList();
        if (others.stream().anyMatch(client -> client.failed || client.query.compareTo(first.query) < 0)) {
            impatient = null;
            return false;   // memory is about to be released, or an older one is still running
        }
        if (others.stream().noneMatch(client -> client.steps.isEmpty())) {
            // Nobody else is going to release memory
            impatient = null;
            Step step = first.steps.removeFirst();
            first.holdsMemory = true;
            reclaimer.run(step.run(), others.reversed()).forEach(dropped -> {
                dropped.holdsMemory = false;
                fail(dropped.query);
            });
            return true;
        }
        if (impatient != first) {
            impatient = first;
            impatientSince = nanoTime.getAsLong();
            timer.schedule(this::runSteps, patience);
        }
        if (nanoTime.getAsLong() - impatientSince < patience.toNanos()) {
            return false;
        }
        // the next one has the same time to end
        impatient = null;
        fail(others.getLast().query);
        return true;
    }

    private void fail(String query)
    {
        for (Client client : List.copyOf(clients)) {
            if (client.query.equals(query) && !client.failed) {
                client.failed = true;
                client.steps.clear();
                client.fail.accept("not enough GPU memory: an older query needs it");
            }
        }
    }
}
