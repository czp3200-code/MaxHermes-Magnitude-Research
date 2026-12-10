//! CPU-only ownership model for MaxHermes × Magnitude Phase A-2.
//!
//! This crate deliberately models the ownership boundary. It does not load CUDA,
//! call a driver, or claim to validate CUDA error-code semantics.

use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, Condvar, Mutex,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Prepared = 0,
    SubmittingUnknown = 1,
    IssuedUnfenced = 2,
    FencedInFlight = 3,
    Completed = 4,
    TerminalFault = 5,
    Uncertain = 6,
}

impl Phase {
    fn from_raw(value: u8) -> Self {
        match value {
            0 => Self::Prepared,
            1 => Self::SubmittingUnknown,
            2 => Self::IssuedUnfenced,
            3 => Self::FencedInFlight,
            4 => Self::Completed,
            5 => Self::TerminalFault,
            _ => Self::Uncertain,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SharedPhase(Arc<AtomicU8>);

impl SharedPhase {
    pub fn new() -> Self {
        Self(Arc::new(AtomicU8::new(Phase::Prepared as u8)))
    }

    pub fn get(&self) -> Phase {
        Phase::from_raw(self.0.load(Ordering::Acquire))
    }

    /// Apply a checked, monotonic lifecycle transition.
    ///
    /// The only backward edge is SubmittingUnknown -> Prepared, and callers
    /// may take it only after a positive NotSubmitted result from the adapter.
    pub fn transition(&self, next: Phase) -> Result<(), Phase> {
        loop {
            let raw = self.0.load(Ordering::Acquire);
            let current = Phase::from_raw(raw);
            if current == next {
                return Ok(());
            }
            let allowed = matches!(
                (current, next),
                (Phase::Prepared, Phase::SubmittingUnknown)
                    | (Phase::SubmittingUnknown, Phase::Prepared)
                    | (Phase::SubmittingUnknown, Phase::IssuedUnfenced)
                    | (Phase::SubmittingUnknown, Phase::Uncertain)
                    | (Phase::IssuedUnfenced, Phase::FencedInFlight)
                    | (Phase::IssuedUnfenced, Phase::Uncertain)
                    | (Phase::FencedInFlight, Phase::Completed)
                    | (Phase::FencedInFlight, Phase::TerminalFault)
                    | (Phase::FencedInFlight, Phase::Uncertain)
            );
            if !allowed {
                return Err(current);
            }
            if self.0.compare_exchange(raw, next as u8, Ordering::AcqRel, Ordering::Acquire).is_ok() {
                return Ok(());
            }
        }
    }
}

impl Default for SharedPhase {
    fn default() -> Self {
        Self::new()
    }
}

/// A poison-tolerant sink. Quarantine is intentionally process-lifetime in
/// production; tests own the sink so they can assert exact retirement counts.
pub struct Quarantine<T> {
    items: Mutex<Vec<T>>,
}

impl<T> Quarantine<T> {
    pub fn new() -> Self {
        Self { items: Mutex::new(Vec::new()) }
    }

    pub fn push_all(&self, items: Vec<T>) {
        if items.is_empty() {
            return;
        }
        let mut guard = self.items.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.extend(items);
    }

    pub fn len(&self) -> usize {
        self.items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Inspect retained items while holding the quarantine lock.
    /// Intended for ownership-census assertions in the CPU-only harness.
    pub fn inspect<R>(&self, inspect: impl FnOnce(&[T]) -> R) -> R {
        let guard = self.items
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        inspect(&guard)
    }
}

impl<T> Default for Quarantine<T> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retirement {
    /// A completion boundary was positively observed.
    Completed,
    /// A separately classified terminal condition proves work can no longer
    /// access the retained resources. Error propagation is handled elsewhere.
    TerminalFault,
    /// Neither completion nor terminal cessation is proven: retain everything.
    Uncertain,
}

/// A completion-owned set of backing resources. An implicit Drop is
/// fail-closed: unless explicitly retired with evidence, all resources are
/// quarantined rather than freed.
pub struct BindingLease<T> {
    owned: Option<Vec<T>>,
    quarantine: Arc<Quarantine<T>>,
}

impl<T> BindingLease<T> {
    pub fn new(owned: Vec<T>, quarantine: Arc<Quarantine<T>>) -> Self {
        Self { owned: Some(owned), quarantine }
    }

    pub fn len(&self) -> usize {
        self.owned.as_ref().map_or(0, Vec::len)
    }

    pub fn retire(mut self, outcome: Retirement) {
        let owned = self.owned.take().unwrap_or_default();
        match outcome {
            Retirement::Completed | Retirement::TerminalFault => drop(owned),
            Retirement::Uncertain => self.quarantine.push_all(owned),
        }
    }
}

impl<T> Drop for BindingLease<T> {
    fn drop(&mut self) {
        if let Some(owned) = self.owned.take() {
            self.quarantine.push_all(owned);
        }
    }
}

/// Caller-side guard. It owns the full retained aggregate while the backend
/// reports whether work was submitted. Unknown or post-launch states fail
/// closed; a proven pre-submit failure can release normally.
pub struct CallerGuard<T> {
    lease: Option<BindingLease<T>>,
    phase: SharedPhase,
}

impl<T> CallerGuard<T> {
    pub fn new(lease: BindingLease<T>, phase: SharedPhase) -> Self {
        Self { lease: Some(lease), phase }
    }

    /// Transfer the retained aggregate only after the backend has installed
    /// its completion fence and produced a submission owner.
    pub fn handoff(mut self) -> Result<BindingLease<T>, Self> {
        if self.phase.get() != Phase::FencedInFlight {
            return Err(self);
        }
        match self.lease.take() {
            Some(lease) => Ok(lease),
            None => Err(self),
        }
    }
}

impl<T> Drop for CallerGuard<T> {
    fn drop(&mut self) {
        let Some(lease) = self.lease.take() else { return };
        match self.phase.get() {
            Phase::Prepared => lease.retire(Retirement::Completed),
            Phase::Completed => lease.retire(Retirement::Completed),
            Phase::TerminalFault => lease.retire(Retirement::TerminalFault),
            Phase::SubmittingUnknown
            | Phase::IssuedUnfenced
            | Phase::FencedInFlight
            | Phase::Uncertain => lease.retire(Retirement::Uncertain),
        }
    }
}

/// Narrow seam around the CUDA calls whose failures affect ownership. A
/// production adapter can delegate to the existing Driver function pointers;
/// the test adapter never crosses an FFI boundary.
pub trait CompletionDriver {
    type Error;

    fn graph_launch(&mut self) -> Result<(), Self::Error>;
    /// Test seam after launch has positively returned and before done-event recording.
    /// Production adapters leave this as a no-op; CPU tests can inject a panic here.
    fn after_graph_launch(&mut self) {}
    fn record_done(&mut self) -> Result<(), Self::Error>;
    fn record_end(&mut self) -> Result<(), Self::Error>;
    fn flush(&mut self) -> Result<(), Self::Error>;
    fn event_query(&mut self) -> Result<bool, Self::Error>;
    fn event_synchronize(&mut self) -> Result<(), Self::Error>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum IssueError<E> {
    NotSubmitted(E),
    IssuedUnfenced(E),
}

/// Backend-side guard for GraphExec and host-gate ownership. Before launch it
/// may release normally. Once launch may have happened, Drop quarantines.
struct BackendGuard<T> {
    resources: Option<Vec<T>>,
    phase: SharedPhase,
    quarantine: Arc<Quarantine<T>>,
}

impl<T> BackendGuard<T> {
    fn new(resources: Vec<T>, phase: SharedPhase, quarantine: Arc<Quarantine<T>>) -> Self {
        Self { resources: Some(resources), phase, quarantine }
    }

    fn disarm(mut self) -> BackendSubmission<T> {
        BackendSubmission {
            resources: self.resources.take(),
            quarantine: Arc::clone(&self.quarantine),
            phase: self.phase.clone(),
        }
    }
}

impl<T> Drop for BackendGuard<T> {
    fn drop(&mut self) {
        if let Some(resources) = self.resources.take() {
            match self.phase.get() {
                Phase::Prepared => drop(resources),
                _ => self.quarantine.push_all(resources),
            }
        }
    }
}

/// Issued backend resources. Dropping without an explicit retirement decision
/// is conservative and quarantines the complete resource set.
pub struct BackendSubmission<T> {
    resources: Option<Vec<T>>,
    quarantine: Arc<Quarantine<T>>,
    phase: SharedPhase,
}

impl<T> BackendSubmission<T> {
    pub fn resource_count(&self) -> usize {
        self.resources.as_ref().map_or(0, Vec::len)
    }

    pub fn phase(&self) -> Phase {
        self.phase.get()
    }

    pub fn retire(mut self, outcome: Retirement) {
        let resources = self.resources.take().unwrap_or_default();
        match outcome {
            Retirement::Completed | Retirement::TerminalFault => {
                self.phase.transition(match outcome {
                    Retirement::Completed => Phase::Completed,
                    _ => Phase::TerminalFault,
                }).expect("valid terminal retirement transition");
                drop(resources);
            }
            Retirement::Uncertain => {
                self.phase.transition(Phase::Uncertain).expect("valid uncertain transition");
                self.quarantine.push_all(resources);
            }
        }
    }

    pub fn query<D: CompletionDriver>(&mut self, driver: &mut D) -> Result<bool, D::Error> {
        driver.event_query()
    }

    pub fn synchronize<D: CompletionDriver>(&mut self, driver: &mut D) -> Result<(), D::Error> {
        driver.event_synchronize()
    }
}

impl<T> Drop for BackendSubmission<T> {
    fn drop(&mut self) {
        if let Some(resources) = self.resources.take() {
            self.phase.transition(Phase::Uncertain).expect("valid uncertain transition");
            self.quarantine.push_all(resources);
        }
    }
}

/// Issue a whole-step graph. The phase is set to SubmittingUnknown *before*
/// entering the driver adapter, so a Rust panic inside the adapter cannot be
/// misclassified as a proven NotSubmitted outcome. A returned launch error is
/// treated as NotSubmitted, matching the upstream API's explicit contract.
pub fn issue_whole_step<D, T>(
    driver: &mut D,
    resources: Vec<T>,
    phase: SharedPhase,
    quarantine: Arc<Quarantine<T>>,
) -> Result<BackendSubmission<T>, IssueError<D::Error>>
where
    D: CompletionDriver,
{
    let guard = BackendGuard::new(resources, phase.clone(), quarantine);
    phase.transition(Phase::SubmittingUnknown).expect("launch starts from Prepared");

    if let Err(error) = driver.graph_launch() {
        phase.transition(Phase::Prepared).expect("launch error proves NotSubmitted");
        return Err(IssueError::NotSubmitted(error));
    }

    phase.transition(Phase::IssuedUnfenced).expect("successful graph launch is issued");
    // Keep this boundary distinct from record_done(): a panic here proves that
    // GraphLaunch returned success, while no completion event has been recorded.
    driver.after_graph_launch();

    if let Err(error) = driver.record_done() {
        return Err(IssueError::IssuedUnfenced(error));
    }
    if let Err(error) = driver.record_end() {
        return Err(IssueError::IssuedUnfenced(error));
    }
    if let Err(error) = driver.flush() {
        return Err(IssueError::IssuedUnfenced(error));
    }

    phase.transition(Phase::FencedInFlight).expect("completion fence installed");
    Ok(guard.disarm())
}


// ---------------------------------------------------------------------------
// WholeStepLaunchPermit lifecycle model.
//
// This is a CPU-only executable model of the caller-side permit + retained
// aggregate contract. It intentionally fails closed on implicit Drop once
// submission may have started. It is not a production CUDA implementation.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrackerSnapshot {
    pub encoding: usize,
    pub quarantined: bool,
    pub quarantine_epoch: usize,
    pub waiter_wakeups: usize,
    pub last_completion: Option<u64>,
}

#[derive(Default)]
struct TrackerState {
    encoding: usize,
    quarantined: bool,
    quarantine_epoch: usize,
    waiter_wakeups: usize,
    last_completion: Option<u64>,
}

fn recover_lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Process-lifetime sink for trackers whose submission state is uncertain.
#[derive(Default)]
pub struct TrackerQuarantine {
    trackers: Mutex<Vec<Arc<WholeStepTracker>>>,
}

impl TrackerQuarantine {
    pub fn len(&self) -> usize {
        recover_lock(&self.trackers).len()
    }

    fn retain(&self, tracker: Arc<WholeStepTracker>) {
        let mut trackers = recover_lock(&self.trackers);
        if !trackers.iter().any(|item| Arc::ptr_eq(item, &tracker)) {
            trackers.push(tracker);
        }
    }
}

pub struct WholeStepTracker {
    state: Mutex<TrackerState>,
    waiters: Condvar,
}

impl WholeStepTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { state: Mutex::new(TrackerState::default()), waiters: Condvar::new() })
    }

    pub fn snapshot(&self) -> TrackerSnapshot {
        let state = recover_lock(&self.state);
        TrackerSnapshot {
            encoding: state.encoding,
            quarantined: state.quarantined,
            quarantine_epoch: state.quarantine_epoch,
            waiter_wakeups: state.waiter_wakeups,
            last_completion: state.last_completion,
        }
    }

    /// Block until all encoders have retired or the tracker becomes terminal.
    /// Quarantine wakes waiters even if other encoders remain outstanding.
    pub fn wait_until_quiescent_or_quarantined(&self) -> TrackerSnapshot {
        let mut state = recover_lock(&self.state);
        while state.encoding != 0 && !state.quarantined {
            state = self.waiters.wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        TrackerSnapshot {
            encoding: state.encoding,
            quarantined: state.quarantined,
            quarantine_epoch: state.quarantine_epoch,
            waiter_wakeups: state.waiter_wakeups,
            last_completion: state.last_completion,
        }
    }

    /// Mark the tracker terminal after a fenced submission later becomes uncertain.
    /// No encoding debit is changed here: the launch permit was already finished
    /// when the completion fence was installed.
    pub fn quarantine_terminal(self: &Arc<Self>, quarantine: Arc<TrackerQuarantine>) {
        {
            let mut state = recover_lock(&self.state);
            if !state.quarantined {
                state.quarantined = true;
                state.quarantine_epoch = state.quarantine_epoch.saturating_add(1);
            }
            state.waiter_wakeups = state.waiter_wakeups.saturating_add(1);
            self.waiters.notify_all();
        }
        quarantine.retain(Arc::clone(self));
    }

    pub fn acquire(
        self: &Arc<Self>,
        quarantine: Arc<TrackerQuarantine>,
    ) -> Result<WholeStepLaunchPermit, TrackerAcquireError> {
        let mut state = recover_lock(&self.state);
        if state.quarantined {
            return Err(TrackerAcquireError::Quarantined);
        }
        let Some(next) = state.encoding.checked_add(1) else {
            state.quarantined = true;
            state.quarantine_epoch = state.quarantine_epoch.saturating_add(1);
            state.waiter_wakeups = state.waiter_wakeups.saturating_add(1);
            self.waiters.notify_all();
            drop(state);
            quarantine.retain(Arc::clone(self));
            return Err(TrackerAcquireError::EncodingOverflow);
        };
        state.encoding = next;
        Ok(WholeStepLaunchPermit {
            tracker: Arc::clone(self),
            quarantine,
            armed: true,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackerAcquireError {
    Quarantined,
    EncodingOverflow,
}

/// A single encoding reservation. An armed permit never silently decrements
/// on Drop: absent positive NotSubmitted/completion evidence it quarantines.
pub struct WholeStepLaunchPermit {
    tracker: Arc<WholeStepTracker>,
    quarantine: Arc<TrackerQuarantine>,
    armed: bool,
}

impl WholeStepLaunchPermit {
    fn decrement_encoding(&self, state: &mut TrackerState) -> bool {
        if state.encoding == 0 {
            state.quarantined = true;
            state.quarantine_epoch = state.quarantine_epoch.saturating_add(1);
            state.waiter_wakeups = state.waiter_wakeups.saturating_add(1);
            return false;
        }
        state.encoding -= 1;
        if state.encoding == 0 {
            state.waiter_wakeups = state.waiter_wakeups.saturating_add(1);
            self.tracker.waiters.notify_all();
        }
        true
    }

    pub fn release_not_submitted(mut self) -> bool {
        let mut state = recover_lock(&self.tracker.state);
        let valid = self.decrement_encoding(&mut state);
        if !valid {
            drop(state);
            self.quarantine.retain(Arc::clone(&self.tracker));
        }
        self.armed = false;
        valid
    }

    fn finish_ok(&mut self, completion_id: u64) -> bool {
        if !self.armed {
            return false;
        }
        let mut state = recover_lock(&self.tracker.state);
        let valid = self.decrement_encoding(&mut state);
        if valid {
            state.last_completion = Some(completion_id);
        }
        let must_quarantine = state.quarantined;
        drop(state);
        if must_quarantine {
            self.quarantine.retain(Arc::clone(&self.tracker));
        }
        self.armed = false;
        valid
    }

    fn quarantine_now(&mut self) {
        if !self.armed {
            return;
        }
        {
            let mut state = recover_lock(&self.tracker.state);
            if !state.quarantined {
                state.quarantined = true;
                state.quarantine_epoch = state.quarantine_epoch.saturating_add(1);
            }
            let _ = self.decrement_encoding(&mut state);
            state.waiter_wakeups = state.waiter_wakeups.saturating_add(1);
            self.tracker.waiters.notify_all();
        }
        self.quarantine.retain(Arc::clone(&self.tracker));
        self.armed = false;
    }
}

impl Drop for WholeStepLaunchPermit {
    fn drop(&mut self) {
        // A permit dropped without explicit proof is an unknown submission.
        self.quarantine_now();
    }
}

/// Caller guard keeps the permit and the entire retained aggregate together
/// until NotSubmitted is proven or a fenced submission owner accepts handoff.
pub struct WholeStepLaunchGuard<T> {
    permit: Option<WholeStepLaunchPermit>,
    retained: Option<BindingLease<T>>,
    phase: SharedPhase,
}

impl<T> WholeStepLaunchGuard<T> {
    pub fn acquire(
        tracker: &Arc<WholeStepTracker>,
        retained: BindingLease<T>,
        phase: SharedPhase,
        tracker_quarantine: Arc<TrackerQuarantine>,
    ) -> Result<Self, TrackerAcquireError> {
        let permit = tracker.acquire(tracker_quarantine)?;
        Ok(Self { permit: Some(permit), retained: Some(retained), phase })
    }

    pub fn handoff(mut self, completion_id: u64) -> Result<WholeStepSubmission<T>, Self> {
        if self.phase.get() != Phase::FencedInFlight {
            return Err(self);
        }
        let Some(mut permit) = self.permit.take() else {
            return Err(self);
        };
        let tracker = Arc::clone(&permit.tracker);
        let tracker_quarantine = Arc::clone(&permit.quarantine);
        if !permit.finish_ok(completion_id) {
            let _ = self.phase.transition(Phase::Uncertain);
            return Err(self);
        }
        drop(permit);

        let Some(retained) = self.retained.take() else {
            tracker.quarantine_terminal(Arc::clone(&tracker_quarantine));
            let _ = self.phase.transition(Phase::Uncertain);
            return Err(self);
        };
        Ok(WholeStepSubmission {
            retained: Some(retained),
            phase: self.phase.clone(),
            tracker,
            tracker_quarantine,
            completion_observed: false,
        })
    }
}

impl<T> Drop for WholeStepLaunchGuard<T> {
    fn drop(&mut self) {
        match self.phase.get() {
            Phase::Prepared => {
                let safe_to_release = self.permit.take()
                    .map_or(true, WholeStepLaunchPermit::release_not_submitted);
                if let Some(retained) = self.retained.take() {
                    retained.retire(if safe_to_release { Retirement::Completed } else { Retirement::Uncertain });
                }
            }
            Phase::Completed | Phase::TerminalFault => {
                if let Some(mut permit) = self.permit.take() {
                    permit.quarantine_now();
                }
                if let Some(retained) = self.retained.take() {
                    retained.retire(Retirement::Uncertain);
                }
            }
            Phase::SubmittingUnknown | Phase::IssuedUnfenced
            | Phase::FencedInFlight | Phase::Uncertain => {
                if let Some(mut permit) = self.permit.take() {
                    permit.quarantine_now();
                }
                if let Some(retained) = self.retained.take() {
                    retained.retire(Retirement::Uncertain);
                }
            }
        }
    }
}

/// Completion owner for the retained aggregate after the launch permit has
/// been finished against a positively installed completion fence.
pub struct WholeStepSubmission<T> {
    retained: Option<BindingLease<T>>,
    phase: SharedPhase,
    tracker: Arc<WholeStepTracker>,
    tracker_quarantine: Arc<TrackerQuarantine>,
    completion_observed: bool,
}

impl<T> WholeStepSubmission<T> {
    pub fn observe_query(&mut self, complete: bool) -> bool {
        if complete {
            self.completion_observed = true;
        }
        complete
    }

    pub fn observe_synchronize_success(&mut self) {
        self.completion_observed = true;
    }

    /// Call only after a positive completion query or successful synchronize.
    pub fn complete(mut self) {
        let safe_to_release = self.phase.get() == Phase::FencedInFlight && self.completion_observed;
        if safe_to_release {
            let _ = self.phase.transition(Phase::Completed);
        } else {
            self.tracker.quarantine_terminal(Arc::clone(&self.tracker_quarantine));
            if self.phase.get() == Phase::FencedInFlight {
                let _ = self.phase.transition(Phase::Uncertain);
            }
        }
        if let Some(retained) = self.retained.take() {
            retained.retire(if safe_to_release { Retirement::Completed } else { Retirement::Uncertain });
        }
    }

    pub fn mark_uncertain(mut self) {
        if self.phase.get() == Phase::FencedInFlight {
            let _ = self.phase.transition(Phase::Uncertain);
        }
        self.tracker.quarantine_terminal(Arc::clone(&self.tracker_quarantine));
        if let Some(retained) = self.retained.take() {
            retained.retire(Retirement::Uncertain);
        }
    }
}

impl<T> Drop for WholeStepSubmission<T> {
    fn drop(&mut self) {
        if let Some(retained) = self.retained.take() {
            self.tracker.quarantine_terminal(Arc::clone(&self.tracker_quarantine));
            retained.retire(Retirement::Uncertain);
        }
    }
}

#[cfg(test)]
mod whole_step_tracker_internal_tests {
    use super::*;
    use std::thread;

    #[test]
    fn poisoned_tracker_mutex_is_recovered_without_a_second_panic() {
        let tracker = WholeStepTracker::new();
        let poison_target = Arc::clone(&tracker);
        let _ = thread::spawn(move || {
            let _guard = poison_target.state.lock().unwrap();
            panic!("intentionally poison tracker mutex");
        }).join();

        assert_eq!(tracker.snapshot().encoding, 0);
        let quarantine = Arc::new(TrackerQuarantine::default());
        let permit = tracker.acquire(Arc::clone(&quarantine)).unwrap();
        assert!(permit.release_not_submitted());
        assert_eq!(tracker.snapshot().encoding, 0);
        assert!(!tracker.snapshot().quarantined);
    }

    #[test]
    fn encoding_underflow_on_permit_drop_fails_closed() {
        let tracker = WholeStepTracker::new();
        let quarantine = Arc::new(TrackerQuarantine::default());
        let permit = tracker.acquire(Arc::clone(&quarantine)).unwrap();
        recover_lock(&tracker.state).encoding = 0;
        drop(permit);

        assert!(tracker.snapshot().quarantined);
        assert_eq!(quarantine.len(), 1);
    }
}
