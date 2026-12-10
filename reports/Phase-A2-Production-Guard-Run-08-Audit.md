# Phase A-2 Production Guard — Run 08 Audit

Date: 2026-12-10
Repository: czp3200-code/magnitude
Production branch: production/phase-a2-dual-guard
Fixed upstream: d55e0b301857fac8f44dfac7db367a4d32c02b81
Latest research archive at entry: 7367a1c8ed3c8abc61dfc3f6dac93064a91c2b6a
Implementation entry: 6891a6a1179d1b4ffedf1dff0a8bd4a3cd6d97a2
Harness evidence: Run #64, 35/35 PASS (model-only; not production validation)

## 1. Repository and baseline verification

- Production repository exists and is public.
- The production branch exists.
- GitHub compare: base = d55e0b301857fac8f44dfac7db367a4d32c02b81; head = production/phase-a2-dual-guard.
- Compare result: ahead_by=13, behind_by=0, total_commits=13.
- Merge base is exactly the pinned upstream commit.
- Compared files: .github/workflows/phase-a2-production.yml (added); inference/seismic/backends/cuda/src/direct.rs; inference/seismic/backends/cuda/src/driver.rs; inference/seismic/runtime/src/driver.rs; inference/seismic/runtime/src/native/graph.rs.
- No upstream baseline drift was observed.

## 2. Existing production implementation discovered

The production branch already contains initial implementations of:
- WholeStepIssuancePhase / WholeStepIssuance shared monotonic issuance state;
- BackendIssuedGuard in inference/seismic/backends/cuda/src/direct.rs;
- WholeStepCallerGuard in inference/seismic/runtime/src/native/graph.rs;
- WholeStepLaunchPermit::finish_ok / quarantine_unfenced and Drop handling in inference/seismic/runtime/src/driver.rs;
- explicit handoff phase transitions Prepared, SubmittingUnknown, NotSubmitted, IssuedUnfenced, FencedInFlight, HandedOff.

This means the next step is code audit and production validation, not re-implementing the design from scratch.

## 3. Initial audit observations requiring verification

1. WholeStepIssuance::phase maps unknown atomic values to SubmittingUnknown. This is conservative/fail-closed, but tests should cover invalid state values if such state can be injected.
2. BackendIssuedGuard::drop quarantines the GraphExec owner and forgets host-gated/event resources in uncertain phases. Verify every successful transfer path takes each owned resource before disarming, and verify no normal path leaks these resources.
3. WholeStepCallerGuard::finish_ok calls permit.finish_ok before mark_handed_off. If the second transition fails, caller quarantine must still retain the aggregate and quarantine the tracker even though the permit has already been disarmed. This appears fail-closed by inspection but needs a deterministic fault-injection test.
4. WholeStepCallerGuard::drop treats every phase except Prepared and NotSubmitted as uncertain and quarantines. Verify this against all backend return and unwind paths.
5. Audit the backend transition to IssuedUnfenced immediately after successful GraphLaunch and before any fallible operation. Verify event ownership and DirectSubmission transfer order.
6. Verify FencedInFlight is never published before all required event records and stream flush succeed.
7. Verify no panic-safe path synchronizes a stream that may be parked behind a host gate.

These are audit targets, not yet confirmed defects.

## 4. Production CI

Workflow: .github/workflows/phase-a2-production.yml
Workflow run: 48451820632 (run number 8)
Head commit: e6bf2612c54bd9063accb058b8c2bd6f6010b654

Observed job state at audit time:
- checkout: success
- Rust toolchain setup: success
- git diff --check against pinned upstream: success
- cargo check -p seismic-cuda -p seismic-runtime: in progress
- cargo test -p seismic-cuda -p seismic-runtime: pending

No production compile/test success is claimed in this archive. Recheck run 48451820632 before declaring a result.

## 5. Next required work

- Inspect complete DirectBatch::launch_whole_step_no_sync control flow and every BackendIssuedGuard ownership transfer.
- Inspect complete CompiledWholeStep::launch control flow and every CallerGuard terminal path.
- Add deterministic Fake CUDA Driver fault injection at GraphLaunch outcome-unknown, post-launch done-event record, end-event record, flush, DirectSubmission construction, NativeSubmission construction, and final permit handoff.
- Assert exactly-once retirement/quarantine, retained owner counts, host-gated permit retention, and no premature GraphExec/Event/backing destruction.
- Verify panic/unwind behavior and non-panicking Drop behavior.
- Inspect CI result and fix only source-backed failures.
- Keep all production changes on production/phase-a2-dual-guard and all research evidence in this repository.
- Do not change upstream d55e0b301857fac8f44dfac7db367a4d32c02b81.

## 6. Evidence links

- Production compare: https://github.com/czp3200-code/magnitude/compare/d55e0b301857fac8f44dfac7db367a4d32c02b81...production/phase-a2-dual-guard
- Production branch: https://github.com/czp3200-code/magnitude/tree/production/phase-a2-dual-guard
- Workflow run: https://github.com/czp3200-code/magnitude/actions/runs/48451820632
- Prior design entry: https://github.com/czp3200-code/MaxHermes-Magnitude-Research/commit/6891a6a1179d1b4ffedf1dff0a8bd4a3cd6d97a2
- Prior archive: https://github.com/czp3200-code/MaxHermes-Magnitude-Research/commit/7367a1c8ed3c8abc61dfc3f6dac93064a91c2b6a
