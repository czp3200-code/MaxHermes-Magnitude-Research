//! CPU-only ownership model for MaxHermes × Magnitude Phase A-2.
//!
//! This crate deliberately models the ownership boundary. It does not load CUDA,
//! call a driver, or claim to validate CUDA error-code semantics.

use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc, Mutex,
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
