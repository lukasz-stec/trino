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
import io.trino.spi.QueryId;
import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

public class TestGpuMemoryAdmission
{
    private static final QueryId A = new QueryId("a");
    private static final QueryId B = new QueryId("b");
    private static final QueryId C = new QueryId("c");
    private static final QueryId D = new QueryId("d");

    @Test
    public void testWaitsInOrder()
    {
        GpuMemoryAdmission admission = new GpuMemoryAdmission(100);
        assertThat(admission.reserve(A, 60)).isDone();
        ListenableFuture<Void> large = admission.reserve(B, 80);
        ListenableFuture<Void> small = admission.reserve(C, 10);
        assertThat(large).isNotDone();
        // would fit, but must not overtake
        assertThat(small).isNotDone();
        assertThat(admission.getWaitingQueries()).isEqualTo(2);

        admission.release(A);
        assertThat(large).isDone();
        assertThat(small).isDone();
        assertThat(admission.getReservedBytes()).isEqualTo(90);

        admission.release(B);
        admission.release(B);
        admission.release(C);
        assertThat(admission.getReservedBytes()).isZero();
        assertThat(admission.getAdmittedQueries()).isZero();
    }

    @Test
    public void testMoreThanThereIs()
    {
        GpuMemoryAdmission admission = new GpuMemoryAdmission(100);
        assertThat(admission.reserve(A, Long.MAX_VALUE)).isDone();
        ListenableFuture<Void> next = admission.reserve(B, Long.MAX_VALUE);
        assertThat(next).isNotDone();
        admission.release(A);
        assertThat(next).isDone();
        assertThat(admission.getReservedBytes()).isEqualTo(100);
    }

    @Test
    public void testStopWaiting()
    {
        GpuMemoryAdmission admission = new GpuMemoryAdmission(100);
        assertThat(admission.reserve(A, 60)).isDone();
        ListenableFuture<Void> large = admission.reserve(B, 80);
        ListenableFuture<Void> small = admission.reserve(C, 40);
        ListenableFuture<Void> last = admission.reserve(D, 1);
        assertThat(admission.stopWaiting(A)).isFalse();
        assertThat(admission.stopWaiting(B)).isTrue();
        assertThat(admission.stopWaiting(B)).isFalse();
        assertThat(large).isNotDone();
        assertThat(small).isDone();
        assertThat(last).isNotDone();
        // releasing a query that waits does nothing
        admission.release(D);
        assertThat(admission.getWaitingQueries()).isEqualTo(1);
        admission.release(C);
        assertThat(last).isDone();
    }
}
