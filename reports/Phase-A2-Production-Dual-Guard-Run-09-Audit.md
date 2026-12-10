# Phase A-2 Production Dual Guard — Run 09 Audit

Date: 2026-12-10
Production repository: czp3200-code/magnitude
Production branch: production/phase-a2-dual-guard
Pinned upstream: d55e0b301857fac8f44dfac7db367a4d32c02b81
Production HEAD at archive: a975466cd05d2069ab4891ac4498567e0ace30bf
Previous research archive: aa18e1511cdb6d22fe6c9704b6849159f2cbb7d9
Harness evidence: Run #64, 35/35 PASS (model-only; not production validation)

## 1. Baseline and branch

- Production fork and branch were re-read from GitHub.
- The branch head is a975466cd05d2069ab4891ac4498567e0ace30bf.
- Compare against pinned upstream reports ahead_by=15, behind_by=0.
- Merge base remains exactly d55e0b301857fac8f44dfac7db367a4d32c02b81.
- No upstream baseline drift observed.

## 2. Production CI Run #8 failure

Workflow run 48451820632 (run number 8), head e6bf2612c54bd9063accb058b8c2bd6f6010b654:
- Checkout, Rust toolchain, and git diff --check succeeded.
- cargo check failed in inference/seismic/backends/cuda/src/direct.rs:2828 with E0308.
- BackendIssuedGuard::new expected Option<Event>, while EventPool::acquire_stream_sync returned Option<PooledEvent>.
- cargo test was skipped because compile failed.
- This run is not a production test pass.

## 3. Source-backed production patches

### Commit 78d32c8c429d4858389121600ff0ce81c71e36f8
Message: fix(cuda): retain pooled event and fence before submission handoff

- Imported crate::executor::PooledEvent and changed BackendIssuedGuard.done_event and its constructor parameter to Option<PooledEvent>, matching acquire_stream_sync's actual return type.
- Moved issuance.mark_fenced_in_flight() before taking the end Event and constructing DirectSubmission.
- Rationale: if the phase transition fails, BackendIssuedGuard still owns the completion event and can quarantine it. This avoids creating a local DirectSubmission whose Drop may synchronize a stream parked behind a host gate.

### Commit a975466cd05d2069ab4891ac4498567e0ace30bf
Message: fix(runtime): retain submission on failed caller handoff

- Made WholeStepCallerGuard's retained type parameter ?Sized so it can own Arc<dyn Any + Send + Sync>.
- If caller_guard.finish_ok fails after the NativeSubmission has been constructed, the NativeSubmission is deliberately forgotten before returning the error.
- Rationale: NativeSubmission::drop calls route.retire(); the CUDA DirectSubmission retirement path may synchronize its end event. On a host-gated stream that can block. The caller guard separately quarantines the tracker and retains the backing owners.

These are targeted source changes. They are not yet proven by a successful production compile/test run.

## 4. Current audit observations

### Backend Issued Guard
- The issuance state is Prepared -> SubmittingUnknown -> IssuedUnfenced -> FencedInFlight -> HandedOff.
- GraphLaunch errors are separated into proven NotSubmitted and OutcomeUnknown; errors returned by the driver call are treated as uncertain.
- Post-launch done-event record, end-event record, and stream flush occur before FencedInFlight is published.
- Uncertain BackendIssuedGuard Drop quarantines GraphExec ownership and deliberately retains host-gate/event resources.
- PooledEvent must remain a PooledEvent through the guard; forgetting it in an uncertain phase also prevents premature pool reuse.

### Caller Retained Guard
- Caller guard owns the WholeStepLaunchPermit and aggregate retained owners.
- IssuedUnfenced and other nonterminal unwind phases quarantine the tracker and retain the aggregate.
- finish_ok installs the completion fence before the HandedOff transition.
- A failed final handoff now leaks the constructed NativeSubmission to avoid its potentially blocking retirement Drop path.

### Remaining unverified targets
1. Deterministic test for failure of FencedInFlight transition while the backend guard still owns the end event.
2. Deterministic test for failure of HandedOff transition after permit.finish_ok has installed the fence.
3. Panic/unwind injection after DirectSubmission creation and after NativeSubmission creation.
4. Fake CUDA Driver injection for GraphLaunch pre-issue failure, GraphLaunch outcome-unknown, done-event record, end-event record, stream flush, and handoff failures.
5. Exactly-once retirement and no premature GraphExec/Event/PooledEvent/backing-owner destruction under interleavings.
6. Context Closing/Teardown and non-panicking Drop behavior.
7. Re-audit DirectSubmission::drop / NativeSubmission::drop on every caller-side error and unwind path.

## 5. CI state at archive time

- Run #8: completed failure; compile E0308; tests skipped.
- Run #9: head 78d32c8c429d4858389121600ff0ce81c71e36f8; in progress at last check. It does not include the subsequent caller-guard fix.
- Run #10: head a975466cd05d2069ab4891ac4498567e0ace30bf; in progress at last check. This is the current production HEAD.
- No successful production compile or test result is claimed here.

## 6. Next required work

- Wait for Run #10 and inspect full compiler/test logs; fix only source-backed failures.
- Ensure a CI run targets the final current branch HEAD after any further commit.
- Add deterministic state-transition and panic/unwind tests.
- Design a Fake CUDA Driver seam that can test the real launch/record/flush outcome classification without requiring a physical CUDA device.
- Complete Backend Issued Guard and Caller Retained Guard shared-state concurrency audit.
- Validate Context Closing/Teardown and resource retirement under injected faults.
- Keep all changes on production/phase-a2-dual-guard; keep research evidence in this repository.
- Do not change the pinned upstream commit.

## 7. Evidence

- Production branch: https://github.com/czp3200-code/magnitude/tree/production/phase-a2-dual-guard
- Run #8: https://github.com/czp3200-code/magnitude/actions/runs/48451820632
- Run #9: https://github.com/czp3200-code/magnitude/actions/runs/48459151212
- Run #10: https://github.com/czp3200-code/magnitude/actions/runs/48459214341
- Patch commit 78d32c8: https://github.com/czp3200-code/magnitude/commit/78d32c8c429d4858389121600ff0ce81c71e36f8
- Patch commit a975466: https://github.com/czp3200-code/magnitude/commit/a975466cd05d2069ab4891ac4498567e0ace30bf
- Compare against pinned upstream: https://github.com/czp3200-code/magnitude/compare/d55e0b301857fac8f44dfac7db367a4d32c02b81...a975466cd05d2069ab4891ac4498567e0ace30bf
