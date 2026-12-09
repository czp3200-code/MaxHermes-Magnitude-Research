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
