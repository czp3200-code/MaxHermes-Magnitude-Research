use phase_a2_ownership_harness::{
    issue_whole_step, BindingLease, CallerGuard, CompletionDriver, IssueError, Phase,
    Quarantine, Retirement, SharedPhase,
};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

#[derive(Clone)]
struct DropMark(Arc<AtomicUsize>);

impl Drop for DropMark {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

#[derive(Clone, Copy)]
enum Step {
    Ok,
    Error,
    Panic,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FakeError(&'static str);

struct FakeCudaDriver {
    script: VecDeque<Step>,
    query: Result<bool, FakeError>,
    sync: Result<(), FakeError>,
}

impl FakeCudaDriver {
    fn new(script: impl IntoIterator<Item = Step>) -> Self {
        Self {
            script: script.into_iter().collect(),
            query: Ok(false),
            sync: Ok(()),
        }
    }

    fn next(&mut self, operation: &'static str) -> Result<(), FakeError> {
        match self.script.pop_front().unwrap_or(Step::Ok) {
            Step::Ok => Ok(()),
            Step::Error => Err(FakeError(operation)),
            Step::Panic => panic!("injected panic at {operation}"),
        }
    }
}

impl CompletionDriver for FakeCudaDriver {
    type Error = FakeError;

    fn graph_launch(&mut self) -> Result<(), Self::Error> {
        self.next("graph_launch")
    }
    fn record_done(&mut self) -> Result<(), Self::Error> {
        self.next("record_done")
    }
    fn record_end(&mut self) -> Result<(), Self::Error> {
        self.next("record_end")
    }
    fn flush(&mut self) -> Result<(), Self::Error> {
        self.next("flush")
    }
    fn event_query(&mut self) -> Result<bool, Self::Error> {
        self.query.clone()
    }
    fn event_synchronize(&mut self) -> Result<(), Self::Error> {
        self.sync.clone()
    }
}

fn resource(counter: &Arc<AtomicUsize>) -> DropMark {
    DropMark(Arc::clone(counter))
}

#[test]
fn launch_error_is_proven_not_submitted_and_releases_backend_resource() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Error]);

    let result = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    );

    assert!(matches!(result, Err(IssueError::NotSubmitted(FakeError("graph_launch")))));
    assert_eq!(phase.get(), Phase::Prepared);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(quarantine.is_empty());
}

#[test]
fn post_launch_event_failure_quarantines_backend_resources() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Ok, Step::Error]);

    let result = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    );

    assert!(matches!(result, Err(IssueError::IssuedUnfenced(FakeError("record_done")))));
    assert_eq!(phase.get(), Phase::IssuedUnfenced);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
}

#[test]
fn panic_inside_launch_adapter_is_unknown_and_quarantined() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Panic]);

    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = issue_whole_step(
            &mut driver,
            vec![resource(&drops)],
            phase.clone(),
            Arc::clone(&quarantine),
        );
    }));

    assert!(result.is_err());
    assert_eq!(phase.get(), Phase::SubmittingUnknown);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
}

#[test]
fn caller_guard_quarantines_retained_lease_after_issued_unfenced_unwind() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let lease = BindingLease::new(vec![resource(&drops)], Arc::clone(&quarantine));
    let caller = CallerGuard::new(lease, phase.clone());

    phase.transition(Phase::SubmittingUnknown).unwrap();
    phase.transition(Phase::IssuedUnfenced).unwrap();
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _caller = caller;
        panic!("injected caller unwind");
    }));

    assert!(result.is_err());
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
}

#[test]
fn lease_completed_and_terminal_fault_retire_but_uncertain_quarantines() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());

    BindingLease::new(vec![resource(&drops)], Arc::clone(&quarantine))
        .retire(Retirement::Completed);
    assert_eq!(drops.load(Ordering::SeqCst), 1);

    BindingLease::new(vec![resource(&drops)], Arc::clone(&quarantine))
        .retire(Retirement::TerminalFault);
    assert_eq!(drops.load(Ordering::SeqCst), 2);

    BindingLease::new(vec![resource(&drops)], Arc::clone(&quarantine))
        .retire(Retirement::Uncertain);
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert_eq!(quarantine.len(), 1);
}

#[test]
fn fenced_submission_drop_is_fail_closed_until_explicit_retirement() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok]);

    let submission = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    )
    .expect("fake driver should fence successfully");

    assert_eq!(phase.get(), Phase::FencedInFlight);
    drop(submission);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
    assert_eq!(phase.get(), Phase::Uncertain);
}

#[test]
fn explicit_completion_retirement_releases_submission_resources() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok]);

    let submission = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    )
    .unwrap();

    submission.retire(Retirement::Completed);
    assert_eq!(phase.get(), Phase::Completed);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(quarantine.is_empty());
}


#[test]
fn event_query_error_does_not_release_in_flight_resources() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok]);
    driver.query = Err(FakeError("event_query"));

    let mut submission = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    )
    .unwrap();

    assert_eq!(submission.query(&mut driver), Err(FakeError("event_query")));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(submission);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(quarantine.len(), 1);
    assert_eq!(phase.get(), Phase::Uncertain);
}

#[test]
fn event_synchronize_error_does_not_release_in_flight_resources() {
    let drops = Arc::new(AtomicUsize::new(0));
    let quarantine = Arc::new(Quarantine::new());
    let phase = SharedPhase::new();
    let mut driver = FakeCudaDriver::new([Step::Ok, Step::Ok, Step::Ok, Step::Ok]);
    driver.sync = Err(FakeError("event_synchronize"));

    let mut submission = issue_whole_step(
        &mut driver,
        vec![resource(&drops)],
        phase.clone(),
        Arc::clone(&quarantine),
    )
    .unwrap();

    assert_eq!(
        submission.synchronize(&mut driver),
        Err(FakeError("event_synchronize"))
    );
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    drop(submission);
    assert_eq!(quarantine.len(), 1);
}
