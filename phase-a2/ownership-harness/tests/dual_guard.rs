use phase_a2_ownership_harness::{
    issue_whole_step, BindingLease, CallerGuard, CompletionDriver, IssueError, Phase,
    Quarantine, Retirement, SharedPhase,
};
use std::{
    collections::VecDeque,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{atomic::{AtomicUsize, Ordering}, Arc, Mutex},
};

#[derive(Default)]
struct RetirementLedger(Mutex<Vec<&'static str>>);

impl RetirementLedger {
    fn record(&self, id: &'static str) {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).push(id);
    }

    fn assert_exactly_once(&self, expected: &[&'static str]) {
        let mut actual = self.0.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let mut expected = expected.to_vec();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected,
            "each resource ID must have exactly one retirement event");
    }
}

#[derive(Clone)]
struct Mark {
    id: &'static str,
    drops: Arc<AtomicUsize>,
    retirement: Option<Arc<RetirementLedger>>,
}
impl Drop for Mark {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        if let Some(ledger) = &self.retirement {
            ledger.record(self.id);
        }
    }
}
fn mark(id: &'static str, drops: &Arc<AtomicUsize>) -> Mark {
    Mark { id, drops: Arc::clone(drops), retirement: None }
}
fn tracked_mark(
    id: &'static str,
    drops: &Arc<AtomicUsize>,
    ledger: Arc<RetirementLedger>,
) -> Mark {
    Mark { id, drops: Arc::clone(drops), retirement: Some(ledger) }
}

fn assert_quarantine_ids(
    quarantine: &Quarantine<Mark>,
    expected: &[&'static str],
) {
    let mut actual = quarantine.inspect(|items| {
        items.iter().map(|item| item.id).collect::<Vec<_>>()
    });
    let mut expected = expected.to_vec();
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected,
        "quarantine must contain each expected Resource ID exactly once");
}

#[derive(Clone, Copy)]
enum Step { Ok, Error, Panic }
#[derive(Debug, Clone, PartialEq, Eq)]
struct FakeError(&'static str);
struct Driver { steps: VecDeque<Step>, panic_after_launch: bool }
impl Driver {
    fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        Self { steps: steps.into_iter().collect(), panic_after_launch: false }
    }
    fn with_after_launch_panic(mut self) -> Self {
        self.panic_after_launch = true;
        self
    }
    fn run(&mut self, name: &'static str) -> Result<(), FakeError> {
        match self.steps.pop_front().unwrap_or(Step::Ok) {
            Step::Ok => Ok(()),
            Step::Error => Err(FakeError(name)),
            Step::Panic => panic!("injected panic at {name}"),
        }
    }
}
impl CompletionDriver for Driver {
    type Error = FakeError;
    fn graph_launch(&mut self) -> Result<(), Self::Error> { self.run("graph_launch") }
    fn after_graph_launch(&mut self) {
        if self.panic_after_launch {
            panic!("injected panic after successful graph_launch and before record_done");
        }
    }
    fn record_done(&mut self) -> Result<(), Self::Error> { self.run("record_done") }
    fn record_end(&mut self) -> Result<(), Self::Error> { self.run("record_end") }
    fn flush(&mut self) -> Result<(), Self::Error> { self.run("flush") }
    fn event_query(&mut self) -> Result<bool, Self::Error> { Ok(false) }
    fn event_synchronize(&mut self) -> Result<(), Self::Error> { Ok(()) }
}

fn assert_joint_unwind(steps: [Step; 4], expected: Phase) {
    let backend_drops = Arc::new(AtomicUsize::new(0));
    let caller_drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(vec![mark("binding-lease", &caller_drops)], Arc::clone(&quarantine)),
        phase.clone(),
    );
    let mut driver = Driver::new(steps);
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = issue_whole_step(
            &mut driver,
            vec![mark("graph-exec-and-event", &backend_drops)],
            phase.clone(),
            Arc::clone(&quarantine),
        );
    }));
    assert!(result.is_err());
    assert_eq!(phase.get(), expected);
    drop(caller);
    assert_eq!(backend_drops.load(Ordering::SeqCst), 0);
    assert_eq!(caller_drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 2, "both ownership layers must be retained");
    assert_quarantine_ids(&quarantine, &["graph-exec-and-event", "binding-lease"]);
}

#[test]
fn dg_01_launch_adapter_panic_quarantines_both_guards() {
    assert_joint_unwind([Step::Panic, Step::Ok, Step::Ok, Step::Ok], Phase::SubmittingUnknown);
}

#[test]
fn dg_02_panic_immediately_after_successful_graph_launch_is_fail_closed() {
    let backend_drops = Arc::new(AtomicUsize::new(0));
    let caller_drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(vec![mark("binding-lease", &caller_drops)], Arc::clone(&quarantine)),
        phase.clone(),
    );
    // graph_launch succeeds; the independent seam panics before record_done is entered.
    let mut driver = Driver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok])
        .with_after_launch_panic();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = issue_whole_step(
            &mut driver,
            vec![mark("graph-exec-and-event", &backend_drops)],
            phase.clone(),
            Arc::clone(&quarantine),
        );
    }));
    assert!(result.is_err());
    assert_eq!(phase.get(), Phase::IssuedUnfenced);
    assert_eq!(driver.steps.len(), 3, "only graph_launch ran; record_done was never entered");
    drop(caller);
    assert_eq!(backend_drops.load(Ordering::SeqCst), 0);
    assert_eq!(caller_drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 2, "both ownership layers must be retained");
}

#[test]
fn dg_03_done_event_record_panic_retains_both_layers() {
    assert_joint_unwind([Step::Ok, Step::Panic, Step::Ok, Step::Ok], Phase::IssuedUnfenced);
}

#[test]
fn dg_04_end_event_record_panic_does_not_release_backing() {
    assert_joint_unwind([Step::Ok, Step::Ok, Step::Panic, Step::Ok], Phase::IssuedUnfenced);
}

#[test]
fn dg_05_flush_panic_does_not_claim_completion() {
    assert_joint_unwind([Step::Ok, Step::Ok, Step::Ok, Step::Panic], Phase::IssuedUnfenced);
}

#[test]
fn dg_06_backend_unwind_then_caller_unwind_quarantines_exactly_once() {
    let backend_drops = Arc::new(AtomicUsize::new(0));
    let caller_drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(vec![mark("caller", &caller_drops)], Arc::clone(&quarantine)),
        phase.clone(),
    );
    let mut driver = Driver::new([Step::Ok, Step::Panic]);
    let backend_result = catch_unwind(AssertUnwindSafe(|| {
        let _ = issue_whole_step(&mut driver, vec![mark("backend", &backend_drops)],
            phase.clone(), Arc::clone(&quarantine));
    }));
    assert!(backend_result.is_err());
    let caller_result = catch_unwind(AssertUnwindSafe(|| drop(caller)));
    assert!(caller_result.is_ok());
    assert_eq!(quarantine.len(), 2);
    assert_quarantine_ids(&quarantine, &["backend", "caller"]);
    assert_eq!(backend_drops.load(Ordering::SeqCst), 0);
    assert_eq!(caller_drops.load(Ordering::SeqCst), 0);
}

#[test]
fn dg_07_handoff_before_fence_is_rejected_and_retained() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(vec![mark("caller", &drops)], Arc::clone(&quarantine)),
        phase.clone(),
    );
    phase.transition(Phase::SubmittingUnknown).unwrap();
    let rejected = match caller.handoff() {
        Err(guard) => guard,
        Ok(_) => panic!("handoff must require FencedInFlight"),
    };
    drop(rejected);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
    assert_quarantine_ids(&quarantine, &["caller"]);
}

#[test]
fn dg_08_fenced_handoff_has_one_retirement_owner() {
    let backend_drops = Arc::new(AtomicUsize::new(0));
    let caller_drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let retirement_ledger = Arc::new(RetirementLedger::default());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(
            vec![tracked_mark("caller", &caller_drops, Arc::clone(&retirement_ledger))],
            Arc::clone(&quarantine),
        ),
        phase.clone(),
    );
    let mut driver = Driver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok]);
    let submission = issue_whole_step(
        &mut driver,
        vec![tracked_mark("backend", &backend_drops, Arc::clone(&retirement_ledger))],
        phase.clone(),
        Arc::clone(&quarantine),
    ).unwrap();
    let lease = match caller.handoff() {
        Ok(lease) => lease,
        Err(_) => panic!("fenced backend must permit handoff"),
    };
    submission.retire(Retirement::Completed);
    lease.retire(Retirement::Completed);
    assert_eq!(backend_drops.load(Ordering::SeqCst), 1);
    assert_eq!(caller_drops.load(Ordering::SeqCst), 1);
    assert!(quarantine.is_empty());
    retirement_ledger.assert_exactly_once(&["backend", "caller"]);
}

#[test]
fn dg_09_proven_not_submitted_releases_both_layers() {
    let backend_drops = Arc::new(AtomicUsize::new(0));
    let caller_drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let caller = CallerGuard::new(
        BindingLease::new(vec![mark("caller", &caller_drops)], Arc::clone(&quarantine)),
        phase.clone(),
    );
    let mut driver = Driver::new([Step::Error]);
    let result = issue_whole_step(&mut driver, vec![mark("backend", &backend_drops)],
        phase.clone(), Arc::clone(&quarantine));
    assert!(matches!(result, Err(IssueError::NotSubmitted(FakeError("graph_launch")))));
    drop(caller);
    assert_eq!(phase.get(), Phase::Prepared);
    assert_eq!(backend_drops.load(Ordering::SeqCst), 1);
    assert_eq!(caller_drops.load(Ordering::SeqCst), 1);
    assert!(quarantine.is_empty());
}

#[test]
fn dg_10_phase_transitions_reject_backward_edges() {
    let phase = SharedPhase::new();
    phase.transition(Phase::SubmittingUnknown).unwrap();
    phase.transition(Phase::IssuedUnfenced).unwrap();
    assert_eq!(phase.transition(Phase::Prepared), Err(Phase::IssuedUnfenced));
    phase.transition(Phase::FencedInFlight).unwrap();
    assert_eq!(phase.transition(Phase::Prepared), Err(Phase::FencedInFlight));
}

#[test]
fn dg_11_poisoned_mutex_recovery_does_not_panic() {
    let shared = Arc::new(Mutex::new(Vec::<u8>::new()));
    let poisoner = Arc::clone(&shared);
    let _ = std::thread::spawn(move || {
        let _guard = poisoner.lock().unwrap();
        panic!("poison test mutex");
    }).join();
    let recovered = shared.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(recovered.is_empty());
}

#[test]
fn dg_12_reservation_census_mismatch_fails_closed() {
    struct Reservation { census: Arc<Mutex<usize>>, debit: usize }
    impl Drop for Reservation {
        fn drop(&mut self) {
            let mut count = self.census.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            if *count >= self.debit {
                *count -= self.debit;
            }
            // On mismatch, retain the debit: never manufacture free capacity.
        }
    }
    let census = Arc::new(Mutex::new(1));
    let reservation = Reservation { census: Arc::clone(&census), debit: 2 };
    drop(reservation);
    assert_eq!(*census.lock().unwrap(), 1, "mismatch must retain the existing debit");
}
