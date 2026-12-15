//! Track each ABI request until its final callback and backend work complete.

use kapsl_backend_abi::*;
use kapsl_engine_api::{CancellationToken, InferenceRequest};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle, ThreadId};
use std::time::Duration;

struct Run {
    owner: ThreadId,
    token: CancellationToken,
}

struct Probe {
    run: Arc<Run>,
    context: usize,
    callback: Option<KapslRequestCancelledFn>,
}

#[derive(Default)]
struct Entries {
    active: HashMap<u64, Probe>,
    finished: HashSet<u64>,
}

#[derive(Default)]
pub(crate) struct ActiveCancellations {
    entries: Mutex<Entries>,
    quiet: Condvar,
}

pub(crate) struct CancellationRegistration<'a> {
    registry: &'a ActiveCancellations,
    ids: Vec<u64>,
    run: Arc<Run>,
}

impl CancellationRegistration<'_> {
    pub(crate) fn check(&self) -> Result<(), (i32, String)> {
        if self.run.token.is_cancelled() {
            return Err((KAPSL_STATUS_CANCELLED, "GGUF request cancelled".into()));
        }
        Ok(())
    }

    /// Stops the remaining members of a batch that cannot succeed any more.
    pub(crate) fn cancel(&self) {
        self.run.token.cancel();
    }
}

impl Drop for CancellationRegistration<'_> {
    fn drop(&mut self) {
        let mut entries = self
            .registry
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for id in &self.ids {
            entries.active.remove(id);
            entries.finished.insert(*id);
        }
        self.registry.quiet.notify_all();
    }
}

impl ActiveCancellations {
    pub(crate) fn register<'a>(
        &self,
        requests: impl Iterator<Item = (&'a KapslInferenceRequestV1, &'a mut InferenceRequest)>,
    ) -> Result<CancellationRegistration<'_>, (i32, String)> {
        let requests: Vec<_> = requests.collect();
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let mut seen = HashSet::new();
        for (wire, _) in &requests {
            if entries.active.contains_key(&wire.request_id) || !seen.insert(wire.request_id) {
                return Err((
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    format!("duplicate active request ID {}", wire.request_id),
                ));
            }
        }
        let run = Arc::new(Run {
            owner: thread::current().id(),
            token: CancellationToken::new(),
        });
        let mut ids = Vec::with_capacity(requests.len());
        for (wire, decoded) in requests {
            decoded.cancellation = Some(run.token.clone());
            if wire
                .is_cancelled
                .is_some_and(|cb| unsafe { cb(wire.cancellation_context, wire.request_id) != 0 })
            {
                run.token.cancel();
            }
            entries.active.insert(
                wire.request_id,
                Probe {
                    run: Arc::clone(&run),
                    context: wire.cancellation_context as usize,
                    callback: wire.is_cancelled,
                },
            );
            ids.push(wire.request_id);
        }
        Ok(CancellationRegistration {
            registry: self,
            run,
            ids,
        })
    }

    pub(crate) fn cancel(&self, id: u64) -> Result<(), (i32, String)> {
        let entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let Some(probe) = entries.active.get(&id) else {
            return if entries.finished.contains(&id) {
                Ok(())
            } else {
                Err((
                    KAPSL_STATUS_INVALID_ARGUMENT,
                    format!("unknown GGUF request ID {id}"),
                ))
            };
        };
        let run = Arc::clone(&probe.run);
        run.token.cancel();
        // A callback on the inference thread must return before its request can drain.
        if run.owner != thread::current().id() {
            drop(
                self.quiet
                    .wait_while(entries, |entries| {
                        entries
                            .active
                            .get(&id)
                            .is_some_and(|p| Arc::ptr_eq(&p.run, &run))
                    })
                    .unwrap_or_else(|e| e.into_inner()),
            );
        }
        Ok(())
    }
}

pub(crate) fn spawn_monitor(
    registry: Arc<ActiveCancellations>,
    stop: Arc<AtomicBool>,
) -> std::io::Result<JoinHandle<()>> {
    thread::Builder::new()
        .name("kapsl-llama-cancel".into())
        .spawn(move || {
            while !stop.load(Ordering::Acquire) {
                {
                    // Unregistration takes this lock before returning the borrowed callback context.
                    let entries = registry.entries.lock().unwrap_or_else(|e| e.into_inner());
                    for (id, probe) in &entries.active {
                        if probe
                            .callback
                            .is_some_and(|cb| unsafe { cb(probe.context as *mut c_void, *id) != 0 })
                        {
                            probe.run.token.cancel();
                        }
                    }
                }
                thread::sleep(Duration::from_millis(2));
            }
        })
}
