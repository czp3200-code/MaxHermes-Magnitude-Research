# Phase A-2 Production Guard Implementation Entry

> Fixed upstream: `magnitudedev/magnitude@d55e0b301857fac8f44dfac7db367a4d32c02b81`
> Research branch: `phase-a2/dual-guard-unwind-interleaving`
> Harness branch: `phase-a2/ownership-harness`
> Previous archive: `7367a1c8ed3c8abc61dfc3f6dac93064a91c2b6a`
> Harness evidence: Run #64, 35/35 PASS (CPU-only model; not production validation)
> This document is a source-audit/design artifact. It does not modify Magnitude production source.

## 1. Scope and implementation boundary

The next phase is production resource-safety work, not another expansion of the CPU-only model. Production code must remain separate from the research Harness. The fixed upstream commit is read-only; production changes require a dedicated writable fork/branch based on that exact commit, with independent production CI.

No claim in this document means a production fix has been applied or passed.

## 2. Backend path: fixed-source findings

File: `inference/seismic/backends/cuda/src/direct.rs`, function `DirectBatch::launch_whole_step_no_sync`.

Observed order at the pinned commit:

1. Enter CUDA context.
2. Acquire the end event before launch.
3. Enqueue cross-stream waits.
4. Optionally create a host-gated flight guard.
5. Optionally acquire the host-gated done event.
6. Call `graph.exec.raw().launch(&stream)`.
7. After successful GraphLaunch, create `replayed = vec![Arc::clone(&graph.exec)]`.
8. Record done event, record end event, flush submission.
9. On an explicit post-launch `Err`, quarantine `replayed`, forget the host-gated guard, and return `IssuedUnfenced`.
10. On success, transfer host-gated completion tracking and return `DirectSubmission`.

The explicit error branch is fail-closed. However, the local `replayed` vector and host-gated guard are not themselves protected by a panic-safe ownership guard across the post-GraphLaunch window. A Rust unwind between successful GraphLaunch and the explicit error/success ownership transfer can therefore take a different destructor path from the explicit `IssuedUnfenced` branch.

### Backend Issued Guard contract

The production guard must be constructed before entering the uncertain submission window and own, before GraphLaunch:

- a strong `Arc<GraphExecOwner>` reference;
- the optional host-gated flight permit;
- enough state to distinguish definitely-not-submitted from possibly-issued work;
- the end/done event ownership until successful transfer.

Required phases:

- `Prepared`: all pre-launch resources acquired; no submission attempted.
- `SubmittingUnknown`: immediately before calling the driver GraphLaunch. Panic/unwind here is conservatively retained.
- `NotSubmitted`: only after a return path whose contract proves GraphLaunch did not issue work.
- `IssuedUnfenced`: GraphLaunch returned success; completion events/flush are not yet all established.
- `FencedInFlight`: done/end event recording and flush succeeded, and the resulting submission object owns the backend resources.
- `Completed`: completion was positively observed; this is not interchangeable with FencedInFlight.

Drop policy:

- `Prepared` and proven `NotSubmitted`: release resources normally.
- `SubmittingUnknown` and `IssuedUnfenced`: quarantine the graph owner and retain host-gated permit; do not synchronize a potentially parked host-gated stream from this path.
- `FencedInFlight`: ownership must already have transferred to `DirectSubmission`; the guard must be disarmed only after that transfer is complete.
- `Completed`: retire only after a positive completion result.

A guard must not set `FencedInFlight` before the end event record and flush both succeed.

## 3. Caller path: fixed-source findings

File: `inference/seismic/runtime/src/native/graph.rs`, `CompiledWholeStep::launch`.

Observed behavior:

- `WholeStepLaunchPermit` is acquired before submission.
- The retained aggregate is held by `self.retained`.
- On the explicit `IssuedUnfenced` result, the code intentionally forgets a cloned retained aggregate and calls `permit.quarantine_unfenced`.
- On the explicit `NotSubmitted` result, the permit is dropped normally.
- On success, `NativeSubmission::from_cuda_direct` is constructed before `permit.finish_ok`.

File: `inference/seismic/runtime/src/driver.rs`, `WholeStepLaunchPermit::Drop`.

Observed behavior: when armed, Drop decrements the encoding count and notifies waiters, but does not set tracker quarantine, bump the global quarantine epoch, or permanently retain the tracker. The explicit `quarantine_unfenced` method performs those operations; ordinary unwinding does not automatically call it.

### Caller Retained Guard contract

The caller guard must own:

- an `Option<WholeStepLaunchPermit>` so Drop can explicitly consume/quarantine it;
- a strong clone of the retained aggregate;
- the shared issuance phase (or a monotonic phase handoff from the backend);
- the ownership token/reservation needed to prevent `WholeStepGraphReservation` credit from being returned while work may still be active.

Drop policy:

- Proven `NotSubmitted`: release retained clone and drop permit normally.
- `SubmittingUnknown` / `IssuedUnfenced`: permanently retain the aggregate and quarantine the permit/tracker.
- `FencedInFlight`: retain the aggregate until NativeSubmission construction and handoff have completed; do not disarm before the receiving owner has accepted it.
- `Completed`: allow normal retirement only after positive completion evidence.

The guard's Drop path must be non-panicking, including poisoned mutex handling and error formatting. A second panic during unwinding is not acceptable.

## 4. Cross-guard handoff invariants

1. Backend and caller guards must share one monotonic issuance state; neither may independently infer that the other has completed a handoff.
2. Before GraphLaunch, both guards are armed.
3. After GraphLaunch succeeds, backend state changes to IssuedUnfenced before any fallible event record, flush, allocation, formatting, or callback.
4. Backend may transfer to FencedInFlight only after all required event records and flush succeed.
5. Caller may release its retained clone only after NativeSubmission has accepted an independent strong owner.
6. If either side unwinds while phase is SubmittingUnknown or IssuedUnfenced, both resource domains fail closed.
7. Exactly one terminal retirement or quarantine decision is recorded per resource ID.
8. Never call stream synchronization from the post-GraphLaunch error/unwind path when the graph may be parked at a host gate.

## 5. CUDA completion/error classification work

The pinned source already distinguishes device-loss errors through `DriverError::is_device_loss`, and `DirectSubmission::drop` treats an unsuccessful end-event synchronization conservatively by quarantining replayed graph executables.

The next production change must not collapse every CUDA error into “safe to free” or “work is terminal”. Build a classification table with these separate questions:

- Does the error prove the command was never submitted?
- Does it prove the submitted work has reached a terminal state?
- Does it merely mean completion could not be observed?
- Is the CUDA context/device unusable for further work?
- Is destruction of the specific driver object safe after this error?

Until the fixed-source CUDA Driver API contract and tests establish a positive terminal guarantee, query/synchronize errors remain `Uncertain`; resources stay quarantined. Device-loss classification may stop admission and mark the context faulted, but must not by itself be treated as proof that every resource can be immediately destroyed.

## 6. Retirement Ledger

Use a production ledger separate from the Harness ledger. Each entry needs:

- stable resource ID and resource kind;
- owner domain (`backend`, `caller`, `event`, `context`);
- creation/acquisition site;
- phase transitions with sequence number;
- ownership transfer source and destination;
- completion evidence (event query/synchronize result and classified error);
- terminal disposition: `Retired`, `Quarantined`, or `Uncertain`;
- exactly-once retirement assertion.

The ledger must distinguish “destroy attempted”, “destroy returned success”, “destroy skipped”, and “quarantined”; these are not synonyms.

## 7. Context Closing / Teardown

Pinned source: `inference/seismic/backends/cuda/src/driver.rs`, `ContextInner::before_drop`.

Observed behavior:

- Child events, transfer stream, and pinned staging are taken from their fields.
- Child-resource cleanup is attempted only if `Context::enter()` succeeds.
- The return values of event destroy, stream destroy, free-host, and primary-context release are not recorded in a teardown report.
- Primary-context release is attempted even if entering the context failed.

Production work must add a narrow teardown driver seam and a non-panicking teardown report. Each child cleanup must be represented as attempted/succeeded/failed/skipped. An enter failure must not be reported as successful child-resource destruction. Closing must reject new launches while outstanding host-gated flights, graph owners, in-flight events, or uncertain leases remain. No “force drain” is permitted without positive completion evidence.

## 8. Required production test matrix

The production test seam must cover:

1. Panic before GraphLaunch.
2. Driver GraphLaunch returns a proven pre-issue error.
3. Panic while GraphLaunch outcome is unknown.
4. GraphLaunch succeeds, then panic before done-event record.
5. Panic after done-event record but before end-event record.
6. Panic after end-event record but before flush.
7. Flush returns an error.
8. Panic after successful flush but before DirectSubmission construction.
9. Panic during NativeSubmission construction/handoff.
10. Panic after handoff but before permit finish.
11. Event query returns incomplete.
12. Event query returns each classified error class.
13. Event synchronize returns success, device loss, and non-terminal/unknown failure classes.
14. GraphPool pending-drop interleaves with EventPool in-flight/deferred-destroy.
15. Context Closing races with active host-gated flight and new launch admission.
16. Teardown enter/destroy/free/release failures are independently injected.

For each case assert resource IDs, owner counts, retirement count, quarantine contents, tracker admission behavior, and absence of premature GraphExec/Event/backing release.

## 9. Validation gates

- Harness CI: remains a separate model-only gate; current recorded evidence is Run #64, 35/35.
- Production CPU CI: compile and test the modified production crates at the dedicated patch commit.
- CUDA CI: run Fake Driver fault injection and supported hardware tests; report hardware/runtime versions.
- Upstream: do not modify `d55e0b301857fac8f44dfac7db367a4d32c02b81`; do not merge a PR without separate review/approval.

## 10. Current status

- Source audit: started against the exact pinned commit.
- Backend guard: contract specified; production code not yet changed.
- Caller guard: contract specified; production code not yet changed.
- CUDA error classification: classification work required; no blanket “terminal” assumption.
- Retirement Ledger: production schema specified; not yet implemented.
- Context teardown: source gap confirmed; production seam/report not yet implemented.
- Harness Run #64: 35/35 PASS; model evidence only.
- Production CI: no production patch commit exists, so no production CI result is claimed.


## 11. Production implementation progress — 2026-12-10

Production fork: `czp3200-code/magnitude`
Production branch: `production/phase-a2-dual-guard`
Fixed upstream remains: `d55e0b301857fac8f44dfac7db367a4d32c02b81`
Production branch comparison at this checkpoint: 8 commits ahead, 0 behind.

### 11.1 Changes committed (not yet accepted as validated)

- `014756724862db328066bfaaa6d86514eb26d02e`: introduce shared `WholeStepIssuance` phases and backend RAII guard; retain GraphExec, host-gated permit, and event owners on uncertain unwind.
- `de98dbba512ae4e57427eea4724d797e2cc2c252`: make caller permit finalization and quarantine accounting poison-tolerant and non-underflowing.
- `6ada8c46a700e98daa1a9ab331bc0c8eb6a20ee4`: add caller retained-owner guard; keep the retained aggregate until NativeSubmission construction and permit handoff complete.
- `128374f4719e03c23cf4e53150c43d590caa5482`: treat unknown issuance-state values as fail-closed.
- `dc7b362f08077cfd0cc1bcb42db2aa653b967b6e`: make HostGatedFlightGuard lock-poison recovery non-panicking.
- `40cf8d942eb79581019a81f48340d85e964ef297`: add dedicated production Rust validation workflow.
- `af858e7ee38d83abc1e62428ca31c4e8e5586522`: distinguish pre-call GraphLaunch failures from errors returned by the driver call.
- `fb7e273b327a7cf3d64501137b4d6958fbed43e4`: conservatively route ambiguous driver-call outcomes to IssuedUnfenced.

### 11.2 Critical classification refinement

The existing `GraphExec::launch` combined context entry, graph-launch symbol availability, and the actual driver call into one `Result`. The production path now uses `launch_with_outcome`:

- Context-entry failure or missing GraphLaunch symbol: `NotSubmitted`.
- Error returned by the actual GraphLaunch driver call: `OutcomeUnknown`, therefore quarantine.
- Successful GraphLaunch: transition to `IssuedUnfenced` before post-launch event work.

This avoids treating an arbitrary CUDA driver-call error as proof that no work was issued. The CUDA API's exact per-error terminal guarantees still require independent evidence; no error is declared terminal here.

### 11.3 Validation status

- A dedicated GitHub Actions workflow was added for `cargo fmt`, `cargo check -p seismic-cuda -p seismic-runtime`, and crate tests.
- Workflow run #3 (`48451576537`) was observed in progress at this archive checkpoint.
- No successful compile, formatting, test, Fake CUDA Driver, or hardware validation is claimed yet.
- The current edits do not yet implement the full Fake CUDA Driver fault-injection matrix, retirement ledger, or Context Closing/Teardown report.
- Harness Run #64 remains model-only evidence (35/35 PASS), not production validation.

### 11.4 Next gates

1. Complete and inspect production CI run #3; fix every compiler, formatting, and test failure before further claims.
2. Add a narrow Fake CUDA Driver seam that injects panic and driver outcomes around GraphLaunch, done/end event records, flush, and submission construction.
3. Verify exact owner counts and exactly-once retirement/quarantine across both guards.
4. Add the GraphPool pending-drop × EventPool deferred-destroy and Context Closing/Teardown interleavings.
5. Add a production retirement ledger and non-panicking teardown report.
6. Re-run CPU CI and then supported CUDA hardware tests; record hardware/runtime versions.


### 11.5 Follow-up commits and CI corrections

Additional production commits after the first archive checkpoint:

- `a123044adf713c7968cdbf42c94f50e264433b76`: explicitly drop the backend guard's extra Arc after disarming (avoid ignored `Option::take` values).
- `3b53072acf50bfcff5927d8b28acbd40ba2c343d`: explicitly drop caller guard owners after successful handoff.
- `aaa03205dee76dfb9bf1f2599ec371ee56b87a79`: replace whole-workspace formatting gate with patch whitespace validation; the pinned source tree has broad pre-existing rustfmt deltas under the current stable toolchain, so formatting every file would create unrelated churn.
- `ee30621d45bcfaec1a083a90ab1655410421d095`: add CPU-only unit tests for monotonic issuance transitions, NotSubmitted terminal handling, and unknown-state fail-closed behavior.
- `e6bf2612c54bd9063accb058b8c2bd6f6010b654`: fetch full git history in CI so the fixed-upstream-to-HEAD whitespace diff is resolvable.

CI observations:
- Run #3 (`48451576537`) failed at the original whole-workspace `cargo fmt --check`; compile and tests were skipped. This was a repository-wide formatting gate failure, not a compile result.
- Run #6 (`48451749554`) failed because the shallow checkout did not contain the pinned base commit for `git diff`; compile and tests were skipped.
- Run #8 (`48451820632`) passed checkout, Rust installation, and patch whitespace validation; `cargo check` was still in progress at this archive update.
- No production compile or test pass is claimed until Run #8 completes.

The source change now routes actual `cuGraphLaunch` call errors to `OutcomeUnknown`; only failures proven to occur before the driver call are classified `NotSubmitted`. This is a conservative classification boundary, not a blanket claim that any CUDA error is terminal.
