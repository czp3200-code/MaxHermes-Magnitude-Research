# Phase A-2 Production Dual Guard — Run 10 and Guard Audit

Date: 2026-12-10
Production repository: czp3200-code/magnitude
Production branch: production/phase-a2-dual-guard
Pinned upstream: d55e0b301857fac8f44dfac7db367a4d32c02b81
Production HEAD at this audit: 4204b9fd60f29e57ce923616be6265fe9e7fa899
Prior research archive: 690e3125ce879d54eaec8a5d41d65280b049ab82
Harness evidence: #64, 35/35 PASS (model-only; not production validation)

## 1. CI evidence

### Run #9
- Run ID: 48459151212; head: 78d32c8c429d4858389121600ff0ce81c71e36f8.
- Checkout, toolchain, and whitespace checks passed.
- Production crate compilation failed; tests were skipped.
- Errors in graph.rs at WholeStepCallerGuard construction: E0277 (dyn Any + Send + Sync is unsized) and E0599 (guard methods unavailable due to Sized bound).
- This failure motivated the `T: ?Sized` correction in a975466.

### Run #10
- Run ID: 48459214341; head: a975466cd05d2069ab4891ac4498567e0ace30bf.
- Checkout, toolchain, whitespace check, and production crate compilation passed.
- Production crate test target failed to compile with E0596:
  - runtime/src/driver.rs:2498: `permit.quarantine_unfenced(...)` mutably borrows an immutable binding.
  - runtime/src/driver.rs:2595: `permit_a1.quarantine_unfenced(...)` mutably borrows an immutable binding.
- These are test-code mutability errors, not runtime failures. No test suite passed in Run #10.

### Test compile correction
- Commit: 4204b9fd60f29e57ce923616be6265fe9e7fa899.
- Changed only the two test bindings to `let mut permit` and `let mut permit_a1`.
- No production runtime logic changed in this commit.

### Run #11
- Run ID: 48465470766.
- Head: 4204b9fd60f29e57ce923616be6265fe9e7fa899.
- Latest observed status: in_progress; compile step running, tests pending.
- Do not claim PASS until the workflow is completed and test step is successful.

## 2. Backend Issued Guard source audit

Source: `inference/seismic/backends/cuda/src/direct.rs`.

Observed state transitions:
- Prepared -> SubmittingUnknown -> IssuedUnfenced -> FencedInFlight -> HandedOff.
- Transitions use atomic compare_exchange and fail closed for unknown phase values by mapping them to SubmittingUnknown.
- BackendIssuedGuard owns GraphExec, optional HostGatedFlightGuard, end Event, and optional PooledEvent.

Observed launch ordering:
1. Acquire end event before GraphLaunch.
2. For host-gated graphs, acquire PooledEvent and host-gated flight guard before launch.
3. Mark SubmittingUnknown before entering the driver launch call.
4. Distinguish proven GraphLaunch NotSubmitted from OutcomeUnknown.
5. After successful launch, record done event (when host gated), record end event, and flush stream.
6. Release the host-gated guard through a deferred closure that returns true only when done.query() is Ok(true).
7. Publish FencedInFlight before taking the end event out of BackendIssuedGuard and constructing DirectSubmission.
8. Disarm BackendIssuedGuard only after DirectSubmission owns the end event and a replayed GraphExec reference.

Observed failure behavior:
- Any armed BackendIssuedGuard dropped in SubmittingUnknown, IssuedUnfenced, or FencedInFlight quarantines the GraphExec and deliberately retains host gate/end event/PooledEvent rather than invoking potentially unsafe destructors.
- PooledEvent::drop returns its event to EventPool; forgetting it in an uncertain phase prevents premature pool reuse.
- HostGatedFlightGuard::release_when transfers its permit to MemoryGate. The whole-step path's closure uses matches!(done.query(), Ok(true)); query errors do not release the host-gated permit.
- mark_fenced_in_flight occurs before end.take(), so a failed transition leaves the end event in the backend guard for quarantine.

Audit conclusion:
- The core backend ownership ordering is source-consistent and conservative.
- State-machine unit tests cover legal ordered transitions, pre-issue terminal transition, and unknown phase fail-closed behavior.
- They do not exercise BackendIssuedGuard Drop resource quarantine or the real GraphLaunch/event-record/flush failure paths deterministically.
- A Fake CUDA Driver or equivalent seam is still required for those paths.

## 3. Caller Retained Guard source audit

Sources:
- `inference/seismic/runtime/src/native/graph.rs`
- `inference/seismic/runtime/src/driver.rs`
- `inference/seismic/runtime/src/native/mod.rs`
- `inference/seismic/backends/cuda/src/direct.rs`

Observed ownership:
- WholeStepCallerGuard owns WholeStepLaunchPermit and an aggregate retained Arc.
- NativeSubmission::from_cuda_direct wraps DirectSubmission and places the retained Arc in BindingLease.
- NativeSubmission::drop calls route.retire().
- DirectSubmission::drop attempts end.synchronize() unless completion was already observed; failed completion quarantines replayed executables.

Observed handoff:
1. Backend returns a fenced DirectSubmission.
2. Caller wraps it in NativeSubmission.
3. Caller obtains the completion Arc.
4. WholeStepLaunchPermit::finish_ok installs last_write/last_use completion fences and decrements encoding.
5. WholeStepIssuance::mark_handed_off publishes terminal handoff.
6. Only after both transitions succeed does caller guard drop its temporary retained Arc and permit.

Failure behavior:
- Caller guard Drop in Prepared or NotSubmitted allows ordinary permit release.
- Other armed phases quarantine the tracker, wake waiters, retain the tracker permanently for Weak references, and forget the aggregate retained Arc.
- If final handoff fails after NativeSubmission creation, the caller deliberately forgets NativeSubmission because its Drop retires the route and may reach DirectSubmission::drop synchronization.
- If permit.finish_ok has already installed a fence but mark_handed_off fails, quarantine_unfenced still marks the tracker terminal even though the permit is already unarmed.

Audit conclusion:
- The failure branch is intentionally fail-closed and avoids potentially blocking retirement.
- The deliberate process-lifetime retention is a safety fallback, not a reclamation strategy; quantify and document its terminal-failure cost.
- A key unwind gap remains untested: panic/unwind after backend returns DirectSubmission but before it is wrapped in NativeSubmission. In that narrow window, the local DirectSubmission destructor can synchronize while caller guard quarantines only the tracker and aggregate owners.
- Add deterministic panic injection immediately after DirectSubmission creation and immediately after NativeSubmission creation. Verify no blocking Drop, no premature release, and exactly-once completion ownership.
- Also inject failure of FencedInFlight and HandedOff transitions and prove the expected guard still owns all relevant resources.

## 4. Remaining production verification

1. Complete Run #11 and inspect its compile and test results.
2. Add deterministic backend tests for GraphLaunch NotSubmitted, OutcomeUnknown, post-launch done-event record, end-event record, stream flush, and FencedInFlight transition failure.
3. Add panic/unwind tests at backend return, NativeSubmission construction, and final caller handoff.
4. Verify exactly-once retirement and no premature GraphExec/Event/PooledEvent/backing-owner destruction under interleavings.
5. Verify Context Closing/Teardown and non-panicking Drop behavior.
6. Test overlapping trackers, shared mutable allocations, Fill ordering, and unrelated tracker progress under injected faults.
7. Keep production changes on production/phase-a2-dual-guard and keep upstream pinned at d55e0b301857fac8f44dfac7db367a4d32c02b81.

## 5. Evidence links

- Run #9: https://github.com/czp3200-code/magnitude/actions/runs/48459151212
- Run #10: https://github.com/czp3200-code/magnitude/actions/runs/48459214341
- Run #11: https://github.com/czp3200-code/magnitude/actions/runs/48465470766
- Caller guard fix: https://github.com/czp3200-code/magnitude/commit/a975466cd05d2069ab4891ac4498567e0ace30bf
- Test mutability fix: https://github.com/czp3200-code/magnitude/commit/4204b9fd60f29e57ce923616be6265fe9e7fa899
- Backend source: https://github.com/czp3200-code/magnitude/blob/4204b9fd60f29e57ce923616be6265fe9e7fa899/inference/seismic/backends/cuda/src/direct.rs
- Caller source: https://github.com/czp3200-code/magnitude/blob/4204b9fd60f29e57ce923616be6265fe9e7fa899/inference/seismic/runtime/src/native/graph.rs
- Permit source: https://github.com/czp3200-code/magnitude/blob/4204b9fd60f29e57ce923616be6265fe9e7fa899/inference/seismic/runtime/src/driver.rs
