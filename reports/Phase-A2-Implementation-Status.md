# Phase A-2 implementation status

Date: 2026-12-10

## Immutable research baseline

- Upstream: `magnitudedev/magnitude`
- Upstream commit: `d55e0b301857fac8f44dfac7db367a4d32c02b81`
- Research parent archive: `2eae196116fbb88114d4509a0aa72251af345b37`
- Prototype branch: `phase-a2/ownership-harness`

## Implemented in the research repository

- Added an isolated Rust crate at `phase-a2/ownership-harness`.
- Added a shared phase token for backend and caller guards.
- Added poison-tolerant quarantine storage.
- Added fail-closed BindingLease Drop and explicit Completed / TerminalFault / Uncertain retirement.
- Added backend guard transitions around launch, event recording and flush.
- Added a narrow CompletionDriver trait and scripted Fake CUDA Driver.
- Added CPU-only tests for launch failure, post-launch event failure, panic during launch,
  caller unwind, three-state lease retirement, fenced-submission Drop, explicit completion,
  event query failure and event synchronize failure.
- Added a GitHub Actions workflow to run `cargo test --all-targets`.

## Not yet proven

- No test result is claimed yet. The authoring environment has no `rustc` or `cargo`;
  GitHub Actions must supply the first executable Rust validation.
- This prototype is not yet integrated into Magnitude production source.
- The Fake Driver validates Rust ownership behavior only, not CUDA error semantics.
- WholeStepLaunchPermit / tracker / GraphHold reservation integration is not yet implemented.
- GraphPool pending_drop, EventPool deferred_destroy and Context teardown interleavings
  are not yet represented in this first harness.
- CUDA error-to-TerminalFault policy is not yet established.

## Next gates

1. Obtain a green GitHub Actions run; fix compiler/test failures before proceeding.
2. Expand the model with WholeStepLaunchPermit, tracker quarantine epoch and reservation accounting.
3. Add GraphPool pending_drop + EventPool deferred_destroy + Context Closing interleaving tests.
4. Audit the exact upstream caller path before designing a production patch.
5. Keep production changes in a separate research patch/branch; never move the fixed upstream baseline.
6. Only after CPU tests pass, plan isolated RTX 3090 Ti validation.

## Safety invariant

No resource may be released merely because an API returned an error. Release requires
an explicit completion proof or a separately documented terminal-fault proof. Unknown
or unwind states retain the complete resource aggregate.


## Update — 2026-12-10, Phase A-2 continuation

The earlier "Not yet proven" section above describes the state when that report was first written. The following later work supersedes the corresponding status items:

### Completed in the CPU-only Harness

- DG-01 through DG-08 now have per-Resource-ID quarantine/retirement assertions.
- DG-08 has a Retirement Ledger that asserts the backend and caller IDs each retire exactly once in the successful fenced-handoff scenario.
- Added `tests/pool_interleaving.rs` to model GraphPool/Replays `pending_drop`, EventPool `in_flight` / `deferred_destroy`, DirectSubmission GraphExec ownership, host-gated flight, and Context Closing/Teardown fault paths.
- Run #62: 31/31 passed after correcting four expected IDs to match the actual Harness resource markers.
- Run #64: 35/35 passed (2 library, 12 dual_guard, 9 ownership, 4 pool_interleaving, 8 whole_step_permit).

### Research archive

- Detailed source audit: `reports/Phase-A2-DG01-DG08-Ownership-Census-Pool-Teardown.md`
- Archive commit: `7cc4d54bb1807aa3255ad3a898ef0e11f638c1ea`
- Fixed upstream remains `d55e0b301857fac8f44dfac7db367a4d32c02b81`.

### Still not proven / not implemented

- No production Magnitude source file has been changed by this work.
- The new pool/teardown tests are CPU-only models, not CUDA Driver API fault injection.
- The minimal backend-issued and caller-retained RAII production guards are specified but not applied.
- Production crate compile/test and RTX 3090 Ti validation remain separate gates.
