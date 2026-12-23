//! The loop's bookkeeping: the lifecycle phase, recent command ids and the
//! requests that are running or finished.

use std::collections::{HashMap, HashSet, VecDeque};

use kapsl_managed_abi::{ErrorCode, Failure, Method};
use tokio::sync::watch;

use crate::{failure, Cancellation};

/// How many recent command ids and finished request ids are remembered. A
/// reused id within this window is refused; the engine issues fresh ids, so
/// the window only bounds memory in a long-running adapter.
pub(crate) const ID_WINDOW: usize = 1 << 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Phase {
    Created,
    Initializing,
    Initialized,
    Loading,
    Loaded,
    Unloading,
    ShuttingDown,
}

fn not_ready(message: &str) -> Failure {
    failure(ErrorCode::NotReady, message)
}

fn invalid(message: &str) -> Failure {
    failure(ErrorCode::InvalidArgument, message)
}

pub(crate) struct Lifecycle {
    phase: Phase,
}

impl Lifecycle {
    pub(crate) fn new() -> Self {
        Self {
            phase: Phase::Created,
        }
    }

    #[cfg(test)]
    pub(crate) fn phase(&self) -> Phase {
        self.phase
    }

    /// Checks `method` against the phase. `initialize`, `load` and `unload`
    /// move to their in-progress phase; [`Lifecycle::finish`] ends it.
    pub(crate) fn begin(&mut self, method: Method) -> Result<(), Failure> {
        use Method as M;
        use Phase as P;
        match (method, self.phase) {
            (M::Describe, _) => Ok(()),
            (_, P::ShuttingDown) => Err(not_ready("the backend is shutting down")),
            (M::Initialize, P::Created) => {
                self.phase = P::Initializing;
                Ok(())
            }
            (M::Initialize, P::Initializing) => Err(not_ready("initialize is already running")),
            (M::Initialize, _) => Err(invalid("the backend is already initialized")),
            (_, P::Created | P::Initializing) => Err(not_ready("the backend is not initialized")),
            (M::Load, P::Initialized) => {
                self.phase = P::Loading;
                Ok(())
            }
            (M::Load, P::Loading) => Err(invalid("a model is already loading")),
            (M::Load, P::Loaded) => Err(invalid("a model is already loaded")),
            (M::Load, _) => Err(not_ready("the model is unloading")),
            (M::Infer | M::InferBatch | M::InferStream, P::Loaded) => Ok(()),
            (M::Infer | M::InferBatch | M::InferStream, P::Loading) => {
                Err(not_ready("the model is still loading"))
            }
            (M::Infer | M::InferBatch | M::InferStream, _) => Err(not_ready("no model is loaded")),
            (M::Unload, P::Loaded) => {
                self.phase = P::Unloading;
                Ok(())
            }
            (M::Unload, P::Loading) => Err(not_ready("the model is still loading")),
            (M::Unload, P::Unloading) => Err(invalid("the model is already unloading")),
            (M::Unload, _) => Err(invalid("no model is loaded")),
            // Planned memory, reports, health, cancel and KV reports work in
            // every phase after initialize.
            _ => Ok(()),
        }
    }

    /// Ends the in-progress phase `begin` entered for `method`. A failed
    /// unload leaves the model loaded: a failure never reports memory as
    /// released.
    pub(crate) fn finish(&mut self, method: Method, succeeded: bool) {
        use Method as M;
        use Phase as P;
        self.phase = match (method, self.phase, succeeded) {
            (M::Initialize, P::Initializing, true) => P::Initialized,
            (M::Initialize, P::Initializing, false) => P::Created,
            (M::Load, P::Loading, true) => P::Loaded,
            (M::Load, P::Loading, false) => P::Initialized,
            (M::Unload, P::Unloading, true) => P::Initialized,
            (M::Unload, P::Unloading, false) => P::Loaded,
            (_, phase, _) => phase,
        };
    }

    pub(crate) fn shut_down(&mut self) {
        self.phase = Phase::ShuttingDown;
    }
}

/// A set of recent ids with a bounded memory.
pub(crate) struct IdWindow {
    ids: HashSet<u64>,
    order: VecDeque<u64>,
    capacity: usize,
}

impl IdWindow {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            ids: HashSet::new(),
            order: VecDeque::new(),
            capacity,
        }
    }

    /// False when `id` is already in the window.
    pub(crate) fn insert(&mut self, id: u64) -> bool {
        if !self.ids.insert(id) {
            return false;
        }
        self.order.push_back(id);
        if self.order.len() > self.capacity {
            if let Some(oldest) = self.order.pop_front() {
                self.ids.remove(&oldest);
            }
        }
        true
    }

    pub(crate) fn contains(&self, id: u64) -> bool {
        self.ids.contains(&id)
    }
}

struct Live {
    cancel: Cancellation,
    done: watch::Receiver<bool>,
}

/// Requests by engine-issued id.
pub(crate) struct Requests {
    live: HashMap<u64, Live>,
    finished: IdWindow,
}

impl Requests {
    pub(crate) fn new() -> Self {
        Self {
            live: HashMap::new(),
            finished: IdWindow::new(ID_WINDOW),
        }
    }

    pub(crate) fn is_idle(&self) -> bool {
        self.live.is_empty()
    }

    /// How many requests run.
    pub(crate) fn running(&self) -> usize {
        self.live.len()
    }

    /// Registers the requests of one dispatch. Their shared `done` signal is
    /// set after their terminal responses were sent.
    pub(crate) fn start(
        &mut self,
        ids: &[u64],
    ) -> Result<(Vec<Cancellation>, watch::Sender<bool>), Failure> {
        let mut seen = HashSet::new();
        for &id in ids {
            if !seen.insert(id) || self.live.contains_key(&id) || self.finished.contains(id) {
                return Err(invalid(&format!("request id {id} was already used")));
            }
        }
        let (done, receiver) = watch::channel(false);
        let cancels = ids
            .iter()
            .map(|&id| {
                let cancel = Cancellation::default();
                self.live.insert(
                    id,
                    Live {
                        cancel: cancel.clone(),
                        done: receiver.clone(),
                    },
                );
                cancel
            })
            .collect();
        Ok((cancels, done))
    }

    pub(crate) fn finish(&mut self, ids: &[u64]) {
        for &id in ids {
            self.live.remove(&id);
            self.finished.insert(id);
        }
    }

    /// Cancels the named requests. Fails, cancelling nothing, when an id is
    /// neither running nor finished. Returns the signals of the running ones.
    pub(crate) fn cancel(&mut self, ids: &[u64]) -> Result<Vec<watch::Receiver<bool>>, Failure> {
        if let Some(id) = ids
            .iter()
            .find(|&&id| !self.live.contains_key(&id) && !self.finished.contains(id))
        {
            return Err(invalid(&format!("request id {id} is not known")));
        }
        Ok(ids
            .iter()
            .filter_map(|id| self.live.get(id))
            .map(|live| {
                live.cancel.cancel();
                live.done.clone()
            })
            .collect())
    }

    pub(crate) fn cancel_all(&mut self) {
        for live in self.live.values() {
            live.cancel.cancel();
        }
    }
}
