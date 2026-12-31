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

import org.junit.jupiter.api.Test;

import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

import static org.assertj.core.api.Assertions.assertThat;

public class TestGpuMemoryGate
{
    private final List<String> log = new ArrayList<>();
    private final List<Runnable> timers = new ArrayList<>();
    private long free = 100;
    private long time;
    private int victimsToDrop;
    private final GpuMemoryGate gate = new GpuMemoryGate(() -> free, this::runWithVictims, () -> time, (task, _) -> timers.add(task), Duration.ofNanos(10));

    private List<GpuMemoryGate.Client> runWithVictims(Runnable step, List<GpuMemoryGate.Client> victims)
    {
        step.run();
        return victims.subList(0, victimsToDrop);
    }

    private GpuMemoryGate.Client client(String query)
    {
        return new GpuMemoryGate.Client(query, null, _ -> log.add("fail " + query));
    }

    private void step(GpuMemoryGate.Client client, String name, long need)
    {
        gate.submit(client, () -> need, () -> {
            free -= need;
            log.add(name);
        }, null, false);
    }

    private void release(GpuMemoryGate.Client client, long bytes)
    {
        free += bytes;
        gate.release(client);
    }

    private void assertLog(String... expected)
    {
        assertThat(log).containsExactly(expected);
        log.clear();
    }

    @Test
    public void testYoungerWaitsForOlder()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        step(a, "a1", 60);
        step(b, "b1", 60);
        step(b, "b2", 0);
        step(a, "a2", 40);
        // b2 must not overtake b1
        assertLog("a1", "a2");
        assertThat(gate.paused()).isEqualTo(1);
        // however long it takes
        time = 1000;
        timers.forEach(Runnable::run);
        assertLog();
        release(a, 100);
        assertLog("b1", "b2");
        assertThat(gate.paused()).isZero();
    }

    @Test
    public void testOlderComesFirst()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        GpuMemoryGate.Client c = client("c");
        step(b, "b1", 70);
        step(a, "a1", 80);
        // would fit, but a is waiting. Without memory it can go on
        step(c, "c1", 0);
        step(c, "c2", 10);
        assertLog("b1", "c1");
        release(b, 70);
        assertLog("a1", "c2");
    }

    private GpuMemoryGate.Client[] threePaused()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        GpuMemoryGate.Client c = client("c");
        step(a, "a1", 30);
        step(b, "b1", 30);
        step(c, "c1", 30);
        step(b, "b2", 30);
        step(c, "c2", 30);
        // a does not wait, so it may end
        assertLog("a1", "b1", "c1");
        return new GpuMemoryGate.Client[] {a, b, c};
    }

    @Test
    public void testOldestGoesOnIfAllArePaused()
    {
        GpuMemoryGate.Client[] clients = threePaused();
        step(clients[0], "a2", 30);
        assertLog("a2");
        release(clients[0], 60);
        // too little is left for c
        assertLog("b2");
        release(clients[1], 60);
        assertLog("c2");
    }

    @Test
    public void testDropsYoungestIfMemoryRunsOut()
    {
        GpuMemoryGate.Client[] clients = threePaused();
        victimsToDrop = 1;
        step(clients[0], "a2", 30);
        assertLog("a2", "fail c");
        free += 30;
        release(clients[0], 60);
        assertLog("b2");
        gate.release(clients[2]);
        assertThat(gate.paused()).isZero();
    }

    @Test
    public void testFailsYoungerAfterWaiting()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        step(b, "b1", 70);
        step(a, "a1", 80);
        assertLog("b1");
        time = 9;
        timers.removeFirst().run();
        assertLog();
        time = 10;
        gate.submit(client("c"), () -> 0, () -> {}, null, false);
        assertLog("fail b");
        // only once
        gate.submit(client("d"), () -> 0, () -> {}, null, false);
        assertLog();
        release(b, 70);
        assertLog("a1");
    }

    @Test
    public void testPatienceStartsWhenOnlyYoungerAreLeft()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        GpuMemoryGate.Client c = client("c");
        step(a, "a1", 50);
        step(c, "c1", 40);
        step(b, "b1", 70);
        assertLog("a1", "c1");
        time = 1000;
        release(a, 50);
        assertLog();
        time = 1010;
        timers.removeLast().run();
        assertLog("fail c");
    }

    @Test
    public void testFinishingDoesNotWaitForOlder()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        step(b, "b1", 70);
        step(a, "a1", 80);
        gate.submit(b, () -> 20, () -> log.add("finish b"), null, true);
        assertLog("b1", "finish b");
    }

    @Test
    public void testAloneRunsAnyway()
    {
        GpuMemoryGate.Client a1 = client("a");
        GpuMemoryGate.Client a2 = client("a");
        step(a1, "first", 60);
        // the need is an upper bound, and nobody else could release memory
        step(a2, "second", 60);
        assertLog("first", "second");
    }

    @Test
    public void testOtherwise()
    {
        GpuMemoryGate.Client a = client("a");
        step(a, "a1", 90);
        gate.submit(client("b"), () -> 20, () -> log.add("run"), () -> log.add("otherwise"), false);
        assertLog("a1", "otherwise");
        assertThat(gate.paused()).isZero();
    }

    @Test
    public void testReleaseWhilePaused()
    {
        GpuMemoryGate.Client a = client("a");
        GpuMemoryGate.Client b = client("b");
        step(a, "a1", 90);
        step(b, "b1", 20);
        gate.release(b);
        step(b, "b2", 0);
        release(a, 90);
        assertLog("a1");
        assertThat(gate.paused()).isZero();
    }
}
