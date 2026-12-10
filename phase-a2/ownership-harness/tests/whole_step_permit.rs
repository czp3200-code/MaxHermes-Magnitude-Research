use phase_a2_ownership_harness::{
    BindingLease, Phase, Quarantine, SharedPhase, TrackerQuarantine,
    WholeStepLaunchGuard, WholeStepTracker, TrackerAcquireError,
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

struct RetainedProbe {
    drops: Arc<AtomicUsize>,
    reservation_debit: Arc<AtomicUsize>,
}
impl Drop for RetainedProbe {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
        self.reservation_debit.fetch_sub(1, Ordering::SeqCst);
    }
}

fn retained(
    drops: &Arc<AtomicUsize>,
    reservation_debit: &Arc<AtomicUsize>,
    quarantine: Arc<Quarantine<RetainedProbe>>,
) -> BindingLease<RetainedProbe> {
    reservation_debit.store(1, Ordering::SeqCst);
    BindingLease::new(
        vec![RetainedProbe {
            drops: Arc::clone(drops),
            reservation_debit: Arc::clone(reservation_debit),
        }],
        quarantine,
    )
}

fn phase_at(target: Phase) -> SharedPhase {
    let phase = SharedPhase::new();
    if target != Phase::Prepared {
        phase.transition(Phase::SubmittingUnknown).unwrap();
    }
    if matches!(target, Phase::IssuedUnfenced | Phase::FencedInFlight | Phase::Uncertain) {
        phase.transition(Phase::IssuedUnfenced).unwrap();
    }
    if target == Phase::FencedInFlight {
        phase.transition(Phase::FencedInFlight).unwrap();
    }
    if target == Phase::Uncertain {
        phase.transition(Phase::Uncertain).unwrap();
    }
    phase
}

#[test]
fn permit_is_released_only_for_prepared_or_proven_not_submitted() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let phase = SharedPhase::new();
    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase.clone(),
        Arc::clone(&tracker_quarantine),
    ).unwrap();

    assert_eq!(tracker.snapshot().encoding, 1);
    phase.transition(Phase::SubmittingUnknown).unwrap();
    // The adapter returned a positive NotSubmitted result.
    phase.transition(Phase::Prepared).unwrap();
    drop(guard);

    let state = tracker.snapshot();
    assert_eq!(state.encoding, 0);
    assert!(!state.quarantined);
    assert_eq!(state.last_completion, None);
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(debit.load(Ordering::SeqCst), 0);
    assert_eq!(tracker_quarantine.len(), 0);
}

#[test]
fn submitting_unknown_drop_quarantines_tracker_and_entire_retained_aggregate() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase_at(Phase::SubmittingUnknown),
        Arc::clone(&tracker_quarantine),
    ).unwrap();
    drop(guard);

    let state = tracker.snapshot();
    assert_eq!(state.encoding, 0);
    assert!(state.quarantined);
    assert_eq!(state.quarantine_epoch, 1);
    assert!(state.waiter_wakeups >= 1);
    assert_eq!(tracker_quarantine.len(), 1);
    assert_eq!(retained_quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1, "reservation debit must remain held");
}

#[test]
fn issued_unfenced_drop_is_terminal_and_rejects_future_acquire() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase_at(Phase::IssuedUnfenced),
        Arc::clone(&tracker_quarantine),
    ).unwrap();
    drop(guard);

    assert_eq!(
        tracker.acquire(Arc::clone(&tracker_quarantine)).err(),
        Some(TrackerAcquireError::Quarantined)
    );
    assert!(tracker.snapshot().quarantined);
    assert_eq!(retained_quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1);
}

#[test]
fn fenced_in_flight_does_not_retire_until_positive_completion_evidence() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());
    let phase = phase_at(Phase::FencedInFlight);

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase,
        Arc::clone(&tracker_quarantine),
    ).unwrap();
    let mut submission = guard.handoff(42).ok().expect("fenced handoff must succeed");

    assert!(!submission.observe_query(false));
    assert_eq!(tracker.snapshot().encoding, 0, "permit ends when the fence is installed");
    assert_eq!(tracker.snapshot().last_completion, Some(42));
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1);

    assert!(submission.observe_query(true));
    submission.complete();

    let state = tracker.snapshot();
    assert_eq!(state.encoding, 0);
    assert!(!state.quarantined);
    assert_eq!(state.last_completion, Some(42));
    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert_eq!(debit.load(Ordering::SeqCst), 0);
    assert_eq!(retained_quarantine.len(), 0);
}

#[test]
fn completion_query_error_can_be_classified_as_uncertain_without_releasing_resources() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase_at(Phase::FencedInFlight),
        Arc::clone(&tracker_quarantine),
    ).unwrap();
    let submission = guard.handoff(42).ok().unwrap();
    submission.mark_uncertain();

    assert!(tracker.snapshot().quarantined);
    assert_eq!(tracker.snapshot().encoding, 0);
    assert_eq!(tracker_quarantine.len(), 1);
    assert_eq!(retained_quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1);
}


#[test]
fn quarantine_wakes_waiter_even_while_another_encoding_remains() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let first = tracker.acquire(Arc::clone(&tracker_quarantine)).unwrap();
    let second = tracker.acquire(Arc::clone(&tracker_quarantine)).unwrap();

    let waiter_tracker = Arc::clone(&tracker);
    let waiter = std::thread::spawn(move || {
        waiter_tracker.wait_until_quiescent_or_quarantined()
    });

    drop(first); // Unknown Drop quarantines and wakes the waiter.
    let observed = waiter.join().expect("waiter must be woken by quarantine");
    assert!(observed.quarantined);
    assert_eq!(observed.encoding, 1, "the other permit is still outstanding");

    drop(second);
    assert_eq!(tracker.snapshot().encoding, 0);
    assert_eq!(tracker_quarantine.len(), 1, "tracker is retained exactly once");
}


#[test]
fn handoff_before_fence_is_rejected_and_fails_closed_on_drop() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase_at(Phase::SubmittingUnknown),
        Arc::clone(&tracker_quarantine),
    ).unwrap();

    let rejected = guard.handoff(42).err().expect("handoff requires FencedInFlight");
    drop(rejected);

    assert!(tracker.snapshot().quarantined);
    assert_eq!(tracker_quarantine.len(), 1);
    assert_eq!(retained_quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1);
}

#[test]
fn completion_owner_cannot_retire_without_positive_completion_evidence() {
    let tracker = WholeStepTracker::new();
    let tracker_quarantine = Arc::new(TrackerQuarantine::default());
    let drops = Arc::new(AtomicUsize::new(0));
    let debit = Arc::new(AtomicUsize::new(0));
    let retained_quarantine = Arc::new(Quarantine::new());

    let guard = WholeStepLaunchGuard::acquire(
        &tracker,
        retained(&drops, &debit, Arc::clone(&retained_quarantine)),
        phase_at(Phase::FencedInFlight),
        Arc::clone(&tracker_quarantine),
    ).unwrap();
    let submission = guard.handoff(99).ok().unwrap();

    // Calling complete without query=true or successful synchronize is not proof.
    submission.complete();

    assert!(tracker.snapshot().quarantined);
    assert_eq!(tracker_quarantine.len(), 1);
    assert_eq!(retained_quarantine.len(), 1);
    assert_eq!(drops.load(Ordering::SeqCst), 0);
    assert_eq!(debit.load(Ordering::SeqCst), 1);
}
