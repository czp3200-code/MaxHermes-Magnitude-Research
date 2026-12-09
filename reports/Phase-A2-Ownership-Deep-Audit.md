# Phase A-2 Ownership Deep Audit

Date: 2026-12-10

## Immutable baselines

- Magnitude upstream: d55e0b301857fac8f44dfac7db367a4d32c02b81
- Research parent: 2eae196116fbb88114d4509a0aa72251af345b37
- Harness branch: phase-a2/ownership-harness
- PR: #1

All production observations below were re-read from the exact upstream commit above. No production fix is claimed.

## 1. CI result and correction

PR #1 head before correction: 27fb32e29df726cb31170366c3149c16f2582a78.

GitHub Actions run #6 / run ID 48429291495 failed. Checkout and Rust toolchain installation succeeded; cargo test --all-targets failed to compile the integration test because FakeCudaDriver::event_query and event_synchronize clone Result<_, FakeError>, while FakeError did not implement Clone.

Minimal correction committed to the harness branch:
- Commit: faaab19b700f5bc865a7034d7f2536d9781cdef0
- File: phase-a2/ownership-harness/tests/ownership.rs
- Change: add Clone to FakeError derives.

At report time, no Actions run for the corrected head had yet been returned by workflow-run lookup. The correction is committed but not CI-verified.

## 2. Upstream source evidence

Fixed source links:
- [CUDA DirectBatch whole-step launch](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2665-L2742)
- [WholeStepLaunchError and DirectSubmission Drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/direct.rs#L2839-L2848)
- [Native whole-step caller handoff](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph.rs#L8727-L8775)
- [WholeStepLaunchPermit lifecycle](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/driver.rs#L459-L539)
- [WholeStepGraphReservation](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/mod.rs#L397-L430)
- [GraphPool clear_unheld and pending_drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/runtime/src/native/graph_replays.rs#L1230-L1370)
- [EventPool lifecycle](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L83-L150)
- [EventPool stream-sync retirement](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/executor.rs#L240-L260)
- [ContextInner before_drop](https://github.com/magnitudedev/magnitude/blob/d55e0b301857fac8f44dfac7db367a4d32c02b81/inference/seismic/backends/cuda/src/driver.rs#L980-L1043)

## 3. Confirmed source facts (A)

### 3.1 Backend issue boundary

DirectBatch::launch_whole_step_no_sync acquires its end event and any required host-gated resources before graph launch. Failures before graph.exec.raw().launch(&stream) succeeds map to NotSubmitted.

After launch succeeds, the code creates a replayed GraphExec Arc set, then records the optional done event, end event, and flushes the stream. A returned post-launch error explicitly calls quarantine_execs(replayed) and forgets the host-gated guard.

This is Result-path protection. There is no RAII guard spanning the full post-launch window. If Rust unwinding occurs inside the post-launch closure, the later explicit Err branch is bypassed. This is the primary backend guard gap.

Successful end-event record plus flush establishes a completion marker in stream order; it does not mean GPU work has completed. DirectSubmission retains the event and replayed GraphExec references. Its Drop attempts end-event synchronization and quarantines replayed executables if completion cannot be established.

### 3.2 Caller / permit boundary

The caller rechecks tracker quarantine and cross-tracker allocation quarantine before launch. It then calls the backend.

- NotSubmitted: drops the permit normally.
- IssuedUnfenced: keeps the retained aggregate alive, quarantines the WholeStepTracker, and returns an unfenced error.
- Success: wraps DirectSubmission in NativeSubmission, obtains its completion handle, and calls permit.finish_ok.

The retained aggregate built by finalize_compiled_whole_step contains the graph, tracker, WholeStepGraphReservation, and runs. A caller-side guard must cover this aggregate, not just one backing allocation or graph pointer.

### 3.3 WholeStepLaunchPermit

WholeStepLaunchPermit::drop decrements the tracker's encoding count and wakes waiters when armed. quarantine_unfenced sets the tracker's terminal error, increments the global quarantine epoch, decrements encoding, wakes waiters, and deliberately retains the tracker.

Normal Drop is not equivalent to quarantine. An unwind after backend launch but before the caller's explicit IssuedUnfenced match arm can release encoding without setting tracker quarantine. Shared backend/caller issue state must close this gap.

### 3.4 WholeStepGraphReservation

WholeStepGraphReservation::drop returns its census debit under a mutex. Reservation creation and Drop currently use expect on the debit mutex; arithmetic invariants also use expect. This is not panic-safe under mutex poisoning and can cause a second panic during unwinding. A safe design must make terminal ownership explicit and make Drop non-panicking.

### 3.5 GraphPool pending_drop

ReplayEntries maintains both graphs and pending_drop. For backends that do not update in flight, released graphs move to pending_drop unless graph.idle() returns Ok(true). Query errors are treated as not idle.

clear_unheld takes and drops only entries.graphs; it does not explicitly drain pending_drop. Pending entries remain owned by ReplayEntries until later reaping or Replays destruction. This is a resource-retention / teardown interleaving requiring tests. It is not by itself proof of UAF: the in-flight DirectSubmission and caller retained aggregate must also be traced.

### 3.6 EventPool

- Dropped PooledEvent returns its Event to EventPool.
- Stream-sync event query errors are treated as incomplete and keep the event in in_flight, not ready.
- Overflow events may enter deferred_destroy while a host-gated flight is active.
- Deferred events are drained when the context reports no active host-gated flight.

This protects against premature Event reuse in the inspected paths. It does not independently protect GraphExec or backing resources, and it is not a context teardown proof.

### 3.7 Context teardown

ContextInner::before_drop takes the blocking-event and staging collections. If enter() succeeds, it destroys events and transfer stream and frees staging. Return values of these low-level destroy/free calls are not checked in this path. It then calls primary-context release without checking its return value.

If enter() fails, explicit child-resource destruction is skipped, while primary-context release is still attempted. This is a teardown observability and ordering gap requiring fault injection. Do not treat Context Drop or primary-context release attempt as proof that every outstanding graph/event operation has safely completed.

## 4. Harness audit findings

1. SharedPhase::set permits arbitrary overwrites. Add checked transitions or a monotonic state machine.
2. BackendSubmission::retire(Retirement) accepts caller-supplied Completed and TerminalFault without a proof object. Replace free-form labels with evidence-bearing tokens produced only by successful completion checks or documented terminal teardown proof.
3. query() returning Ok(true) does not transition state or retire resources; synchronize() returning Ok(()) likewise does not transition state. Model those success paths explicitly, preserving resources on false/error.
4. CallerGuard::drop maps Prepared to Completed. Separate NotSubmitted from Completed; both may permit release but are different evidence.
5. TerminalFault currently releases resources exactly like Completed. No CUDA error classification or context-termination proof is encoded.
6. Backend and caller guards have not been tested unwinding together, including exactly-once quarantine and reservation debit retention.
7. Poison recovery in quarantine mutex is good, but Vec growth in a Drop path may allocate. Production design must minimize work and avoid secondary panic in Drop.
8. Harness does not yet model GraphPool pending_drop, EventPool deferred_destroy, Context Closing, or reservation/permit/tracker aggregate.

## 5. Minimum production patch direction (not implemented)

Keep the upstream baseline unchanged. Prototype only in the research branch.

### Backend layer
- Construct a backend issue guard before graph launch.
- It owns a strong GraphExec owner reference and host-gated flight guard before the first operation that may issue work.
- Mark IssuedUnfenced immediately after launch success, before any later fallible operation.
- Drop in Prepared may release normally; Drop in IssuedUnfenced must quarantine GraphExec and host-gated resources.
- Disarm only after completion events are recorded and stream flush succeeds; transfer owned references into DirectSubmission.

### Caller layer
- Construct a caller guard before calling the backend.
- It owns the full retained aggregate, WholeStepLaunchPermit, and shared issue state.
- On NotSubmitted, release aggregate and permit normally.
- On IssuedUnfenced or unknown unwind state, quarantine the full aggregate and tracker; do not let ordinary permit Drop clear encoding protection.
- On success, transfer aggregate into NativeSubmission and finish permit exactly once.
- Reservation debit remains held while retained aggregate is quarantined.

### Retirement evidence

Use separate proof types for:
- NotSubmitted: backend contract proves launch was not accepted.
- Completed: event query/synchronize proves the completion boundary.
- TerminalFault: documented CUDA/context teardown condition proves the device can no longer access these resources.
- Uncertain: all other cases; retain.

Do not infer TerminalFault merely from a generic DriverError or broad DeviceLost label.

## 6. Required next tests

1. Panic at every boundary after graph launch: immediately after launch, after replayed-owner capture, during done-event record, during end-event record, during flush, and immediately before backend guard disarm.
2. Caller unwind after backend success but before NativeSubmission handoff; before permit finish; during reservation release.
3. Both guards unwind together: assert one quarantine transfer, no double free, and no accidental permit release.
4. GraphPool pending_drop query false/error while last GraphHold is released and Replays teardown begins.
5. EventPool deferred_destroy while host-gated flight is active; then flight release, drain, and Context Closing interleavings.
6. Context enter failure; event destroy failure; stream destroy failure; host free failure; primary context release failure. Assert diagnostic observability and no false completion claim.
7. WholeStepGraphReservation debit remains charged during uncertain quarantine and returns only after explicit safe retirement proof.
8. Run all CPU tests on corrected harness head; then add deterministic multithreaded interleavings before GPU testing.

## 7. Conclusion

The strongest confirmed production gap is the absence of a backend RAII owner guard across the post-launch, pre-fence window, combined with a caller permit whose ordinary Drop releases encoding unless the explicit unfenced error arm runs. The minimum safe repair is a shared, monotonic issue state observed by both guards, with full aggregate ownership retained until a NotSubmitted proof, completed-fence handoff, or explicit quarantine.

No production patch has been applied. No GPU fault has been reproduced. The corrected CPU harness has not yet received a confirmed green Actions result.
