# Phase A-2 CPU-only ownership harness

This crate is an isolated executable model for the ownership rules being designed
for Magnitude's CUDA WholeStep path.

## Scope

- Double-layer backend/caller RAII ownership guards.
- `Prepared`, `SubmittingUnknown`, `IssuedUnfenced`, `FencedInFlight` and retirement phases.
- BindingLease's three retirement outcomes: Completed, TerminalFault, Uncertain.
- A narrow `CompletionDriver` seam and a scripted Fake CUDA Driver.
- `catch_unwind` tests for panics around launch and caller teardown.
- Query / synchronize failures retaining in-flight resources.

## Run

```bash
cd phase-a2/ownership-harness
cargo test --all-targets
```

GitHub Actions runs the same command on pushes to this branch and on pull requests
that touch this crate.

## Critical limitations

This is a CPU-only ownership model, **not a patch integrated into
`magnitudedev/magnitude`**. It does not load CUDA, invoke FFI, emulate actual
CUDA Driver error codes, or prove that a real GPU has stopped accessing memory.
The upstream baseline remains the immutable commit:

`d55e0b301857fac8f44dfac7db367a4d32c02b81`

The harness's `TerminalFault` outcome is a caller-supplied proof classification;
it must not be inferred from an arbitrary CUDA error. Production integration
requires mapping individual CUDA errors and context/device teardown evidence.

The current execution environment used to author this branch has no Rust toolchain
(`rustc` / `cargo` unavailable). Therefore no local test pass is claimed.
The GitHub Actions result must be inspected before treating this harness as
validated.


## Latest validated status — 2026-12-10

GitHub Actions Run #64 passed **35/35**:
- 2 library unit tests
- 12 dual-guard tests (DG-01–DG-12)
- 9 ownership tests
- 4 GraphPool × EventPool × Context teardown model tests
- 8 WholeStep permit/tracker tests

DG-01–DG-08 now include per-Resource-ID census assertions. DG-08 additionally checks a Retirement Ledger for exactly one retirement event per expected resource ID in the successful fenced-handoff scenario.

`tests/pool_interleaving.rs` is a CPU-only lifecycle model. It does not call CUDA, inject real Driver API errors, or prove GPU completion semantics. The Harness remains separate from Magnitude production code; the immutable upstream baseline is unchanged.
