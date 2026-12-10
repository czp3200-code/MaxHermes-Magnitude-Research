//! CPU-only model of GraphPool × EventPool × Context teardown interleavings.
//!
//! This file tests the ownership protocol inferred from the pinned CUDA source.
//! It is not a production CUDA driver test and does not claim real driver semantics.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

#[derive(Clone)]
struct ExecOwner(Arc<ExecInner>);

struct ExecInner {
    drops: Arc<AtomicUsize>,
}

impl ExecOwner {
    fn new(drops: Arc<AtomicUsize>) -> Self {
        Self(Arc::new(ExecInner { drops }))
    }
}

impl Drop for ExecInner {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct GraphPoolModel {
    cached: Vec<ExecOwner>,
    pending_drop: Vec<ExecOwner>,
}

impl GraphPoolModel {
    fn evict_cached(&mut self, idle: Result<bool, ()>) {
        let graph = self.cached.pop().expect("one cached graph");
        if idle == Ok(true) {
            drop(graph);
        } else {
            self.pending_drop.push(graph);
        }
    }

    // Mirrors Replays::clear_unheld: clear cached graphs, not pending_drop.
    fn clear_unheld(&mut self) {
        self.cached.clear();
    }

    fn reap_pending(&mut self, idle: Result<bool, ()>) {
        if idle == Ok(true) {
            self.pending_drop.clear();
        }
    }
}

#[derive(Default)]
struct EventPoolModel {
    ready: Vec<u64>,
    in_flight: Vec<u64>,
    deferred_destroy: Vec<u64>,
    destroyed: Vec<u64>,
}

impl EventPoolModel {
    fn release_stream_sync(&mut self, id: u64, query: Result<bool, ()>) {
        if query == Ok(true) {
            self.ready.push(id);
        } else {
            // NOT_READY and query errors are both fail-closed.
            self.in_flight.push(id);
        }
    }

    fn poll_in_flight(&mut self, id: u64, query: Result<bool, ()>) {
        if query == Ok(true) {
            if let Some(index) = self.in_flight.iter().position(|item| *item == id) {
                self.in_flight.swap_remove(index);
                self.ready.push(id);
            }
        }
    }

    fn overflow_destroy(&mut self, id: u64, active_host_gate: bool) {
        if active_host_gate {
            self.deferred_destroy.push(id);
        } else {
            self.destroyed.push(id);
        }
    }

    fn drain_deferred_if_safe(&mut self, active_host_gate: bool) {
        if !active_host_gate {
            self.destroyed.append(&mut self.deferred_destroy);
        }
    }
}

#[derive(Default)]
struct ExecQuarantine(Mutex<Vec<ExecOwner>>);

impl ExecQuarantine {
    fn retain(&self, exec: ExecOwner) {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(exec);
    }

    fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len()
    }
}

struct DirectSubmissionModel {
    exec: Option<ExecOwner>,
    quarantine: Arc<ExecQuarantine>,
}

impl DirectSubmissionModel {
    fn retire(mut self, synchronize: Result<(), ()>) {
        let exec = self.exec.take().expect("submission owns its graph exec");
        if synchronize.is_ok() {
            drop(exec);
        } else {
            self.quarantine.retain(exec);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ContextPhase {
    Open,
    Closing,
    Closed,
    TeardownFault,
}

#[derive(Default)]
struct ContextLifecycleModel {
    phase: Option<ContextPhase>,
}

impl ContextLifecycleModel {
    fn open() -> Self {
        Self { phase: Some(ContextPhase::Open) }
    }

    fn begin_close(&mut self) {
        self.phase = Some(ContextPhase::Closing);
    }

    fn accepts_launch(&self) -> bool {
        self.phase == Some(ContextPhase::Open)
    }

    fn try_finish(
        &mut self,
        active_host_gate: bool,
        graph_pool: &GraphPoolModel,
        event_pool: &EventPoolModel,
        quarantine: &ExecQuarantine,
    ) -> bool {
        let safe = !active_host_gate
            && graph_pool.pending_drop.is_empty()
            && event_pool.in_flight.is_empty()
            && event_pool.deferred_destroy.is_empty()
            && quarantine.len() == 0;
        if safe && self.phase == Some(ContextPhase::Closing) {
            self.phase = Some(ContextPhase::Closed);
            true
        } else {
            false
        }
    }
}

#[test]
fn graph_pending_drop_and_event_pool_reclaim_interleave_without_early_exec_drop() {
    let drops = Arc::new(AtomicUsize::new(0));
    let exec = ExecOwner::new(Arc::clone(&drops));
    let mut graph_pool = GraphPoolModel::default();
    graph_pool.cached.push(exec.clone());

    let quarantine = Arc::new(ExecQuarantine::default());
    let submission = DirectSubmissionModel {
        exec: Some(exec.clone()),
        quarantine: Arc::clone(&quarantine),
    };
    drop(exec);

    // Eviction sees NOT_READY/query error: keep the graph in pending_drop.
    graph_pool.evict_cached(Err(()));
    graph_pool.clear_unheld();
    assert_eq!(graph_pool.cached.len(), 0);
    assert_eq!(graph_pool.pending_drop.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);

    let mut event_pool = EventPoolModel::default();
    event_pool.release_stream_sync(10, Err(()));
    event_pool.overflow_destroy(11, true);
    assert_eq!(event_pool.in_flight, vec![10]);
    assert_eq!(event_pool.deferred_destroy, vec![11]);
    assert!(event_pool.ready.is_empty());
    assert!(event_pool.destroyed.is_empty());

    // A later positive event query releases the host gate and permits both pools to drain.
    event_pool.poll_in_flight(10, Ok(true));
    event_pool.drain_deferred_if_safe(false);
    graph_pool.reap_pending(Ok(true));
    assert_eq!(event_pool.ready, vec![10]);
    assert_eq!(event_pool.destroyed, vec![11]);
    assert!(graph_pool.pending_drop.is_empty());

    // The in-flight submission remains an independent GraphExec owner.
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    submission.retire(Ok(()));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(quarantine.len(), 0);
}

#[test]
fn query_and_synchronize_errors_keep_graph_and_context_in_closing_state() {
    let drops = Arc::new(AtomicUsize::new(0));
    let exec = ExecOwner::new(Arc::clone(&drops));
    let mut graph_pool = GraphPoolModel::default();
    graph_pool.cached.push(exec.clone());

    let quarantine = Arc::new(ExecQuarantine::default());
    let submission = DirectSubmissionModel {
        exec: Some(exec.clone()),
        quarantine: Arc::clone(&quarantine),
    };
    drop(exec);

    graph_pool.evict_cached(Err(()));
    let mut event_pool = EventPoolModel::default();
    event_pool.release_stream_sync(20, Err(()));
    event_pool.overflow_destroy(21, true);

    let mut context = ContextLifecycleModel::open();
    context.begin_close();
    assert!(!context.accepts_launch());
    assert!(!context.try_finish(true, &graph_pool, &event_pool, &quarantine));

    // DirectSubmission Drop/synchronize failure quarantines its GraphExec owner.
    submission.retire(Err(()));
    assert_eq!(quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert!(!context.try_finish(true, &graph_pool, &event_pool, &quarantine));
    assert_eq!(context.phase, Some(ContextPhase::Closing));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TeardownOp {
    Enter,
    DestroyBlockingEvent,
    DestroyTransferStream,
    FreePinnedStaging,
    ReleasePrimaryContext,
}

#[derive(Default)]
struct FakeTeardownDriver {
    fail: Vec<TeardownOp>,
    calls: Vec<TeardownOp>,
}

impl FakeTeardownDriver {
    fn call(&mut self, op: TeardownOp) -> Result<(), TeardownOp> {
        self.calls.push(op);
        if self.fail.contains(&op) { Err(op) } else { Ok(()) }
    }
}

struct TeardownReport {
    skipped_children: bool,
    errors: Vec<TeardownOp>,
    primary_release_attempted: bool,
}

fn run_teardown_model(driver: &mut FakeTeardownDriver) -> TeardownReport {
    let mut errors = Vec::new();
    let mut skipped_children = false;

    if driver.call(TeardownOp::Enter).is_ok() {
        for op in [
            TeardownOp::DestroyBlockingEvent,
            TeardownOp::DestroyTransferStream,
            TeardownOp::FreePinnedStaging,
        ] {
            if let Err(error) = driver.call(op) {
                errors.push(error);
            }
        }
    } else {
        skipped_children = true;
    }

    if let Err(error) = driver.call(TeardownOp::ReleasePrimaryContext) {
        errors.push(error);
    }

    TeardownReport {
        skipped_children,
        errors,
        primary_release_attempted: true,
    }
}

#[test]
fn context_enter_failure_does_not_misreport_child_cleanup_as_complete() {
    let mut driver = FakeTeardownDriver {
        fail: vec![TeardownOp::Enter],
        calls: Vec::new(),
    };
    let report = run_teardown_model(&mut driver);

    assert!(report.skipped_children);
    assert!(report.errors.is_empty(), "enter failure is represented by skipped_children");
    assert!(report.primary_release_attempted);
    assert_eq!(
        driver.calls,
        vec![TeardownOp::Enter, TeardownOp::ReleasePrimaryContext]
    );
}

#[test]
fn context_teardown_attempts_remaining_operations_and_collects_driver_errors() {
    let mut driver = FakeTeardownDriver {
        fail: vec![
            TeardownOp::DestroyBlockingEvent,
            TeardownOp::FreePinnedStaging,
            TeardownOp::ReleasePrimaryContext,
        ],
        calls: Vec::new(),
    };
    let report = run_teardown_model(&mut driver);

    assert!(!report.skipped_children);
    assert_eq!(
        report.errors,
        vec![
            TeardownOp::DestroyBlockingEvent,
            TeardownOp::FreePinnedStaging,
            TeardownOp::ReleasePrimaryContext,
        ]
    );
    assert!(report.primary_release_attempted);
    assert_eq!(
        driver.calls,
        vec![
            TeardownOp::Enter,
            TeardownOp::DestroyBlockingEvent,
            TeardownOp::DestroyTransferStream,
            TeardownOp::FreePinnedStaging,
            TeardownOp::ReleasePrimaryContext,
        ]
    );
}
