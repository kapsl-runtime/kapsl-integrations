//! The backend behind both fake packs.
//!
//! The fake native pack (`kapsl_backend_v1`) and the fake managed pack
//! (`kapsl-managed-v1`) wrap this one implementation, so the conformance kit
//! sees the same behaviour on both transports. The "model" is a small JSON
//! file; inference echoes the input tensor back.
//!
//! Setting `KAPSL_FAKE_PACK_FAULT` makes a fake break one rule of the
//! contract on purpose. The kit's own tests use it to prove that each check
//! catches what it claims to catch.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

use kapsl_engine_api::{
    BinaryTensorPacket, EngineMetrics, EngineModelInfo, InferenceRequest, MemoryAllocationClass,
    MemoryDomain, MemoryReport,
};
use serde::Deserialize;
use serde_json::{Map, Value};

/// Pack id of the fake native pack.
pub const NATIVE_BACKEND: &str = "fake-native";
/// Pack id of the fake managed pack.
pub const MANAGED_BACKEND: &str = "fake-managed";
/// The only profile either fake serves.
pub const PROFILE: &str = "cpu";
/// Version both fakes report; the packager writes the same value.
pub const PACK_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const FORMATS: [&str; 1] = ["kapsl-fake"];
pub const MODEL_TYPES: [&str; 1] = ["fake-echo"];
pub const TASKS: [&str; 1] = ["generate"];

/// Environment variable that selects a deliberate contract violation.
pub const FAULT_ENV: &str = "KAPSL_FAKE_PACK_FAULT";

/// How long `cancel` and `unload` wait for in-flight work before failing.
const QUIESCE_TIMEOUT: Duration = Duration::from_secs(30);

/// A deliberate contract violation, for testing the conformance kit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// `describe` reports a format the manifest does not list.
    DescribeMismatch,
    /// Inference succeeds before a model is loaded.
    InferBeforeLoad,
    /// A stream skips a sequence number (managed) or names another request
    /// id (native).
    StreamOrder,
    /// `cancel` acknowledges at once and the work runs to completion.
    IgnoreCancel,
    /// Live memory still lists the model after unload.
    LeakAfterUnload,
    /// Settings the pack does not know are ignored instead of rejected.
    AcceptUnknownSettings,
    /// Native: a stream reports how it ended before its last chunk.
    EarlyReport,
}

impl Fault {
    pub const ALL: [(&'static str, Fault); 7] = [
        ("describe-mismatch", Fault::DescribeMismatch),
        ("infer-before-load", Fault::InferBeforeLoad),
        ("stream-order", Fault::StreamOrder),
        ("ignore-cancel", Fault::IgnoreCancel),
        ("leak-after-unload", Fault::LeakAfterUnload),
        ("accept-unknown-settings", Fault::AcceptUnknownSettings),
        ("early-report", Fault::EarlyReport),
    ];

    /// The fault named by `KAPSL_FAKE_PACK_FAULT`, if any. An unknown name
    /// panics so a typo in a test cannot pass as "no fault".
    pub fn from_env() -> Option<Fault> {
        let name = std::env::var(FAULT_ENV).ok()?;
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        match Self::ALL.iter().find(|(known, _)| *known == name) {
            Some((_, fault)) => Some(*fault),
            None => panic!("unknown {FAULT_ENV} value `{name}`"),
        }
    }
}

/// Errors, by contract error kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FakeError {
    InvalidArgument(String),
    NotReady(String),
    Cancelled(String),
    Backend(String),
}

impl FakeError {
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidArgument(message)
            | Self::NotReady(message)
            | Self::Cancelled(message)
            | Self::Backend(message) => message,
        }
    }
}

impl fmt::Display for FakeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for FakeError {}

pub type FakeResult<T> = Result<T, FakeError>;

/// The fake's settings (`options_json` / `options`). Unknown keys are an
/// error, as the contract requires.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// Pause after each streamed chunk.
    #[serde(default = "default_chunk_delay_ms")]
    pub chunk_delay_ms: u64,
    /// Chunks per stream when the request does not set `max_new_tokens`.
    #[serde(default = "default_stream_chunks")]
    pub stream_chunks: u32,
}

fn default_chunk_delay_ms() -> u64 {
    5
}

fn default_stream_chunks() -> u32 {
    3
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            chunk_delay_ms: default_chunk_delay_ms(),
            stream_chunks: default_stream_chunks(),
        }
    }
}

impl Settings {
    /// Parse pack settings. With [`Fault::AcceptUnknownSettings`], keys the
    /// fake does not know are dropped instead of rejected.
    pub fn parse(options: &Map<String, Value>, fault: Option<Fault>) -> FakeResult<Self> {
        let mut options = options.clone();
        if fault == Some(Fault::AcceptUnknownSettings) {
            options.retain(|key, _| key == "chunk_delay_ms" || key == "stream_chunks");
        }
        serde_json::from_value(Value::Object(options))
            .map_err(|error| FakeError::InvalidArgument(format!("pack settings: {error}")))
    }
}

/// The JSON model file both fakes load.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelFile {
    kapsl_fake_model: u32,
    output_name: String,
    weight_bytes: usize,
}

#[derive(Debug, Clone)]
struct FakeModel {
    output_name: String,
    weight_bytes: usize,
}

fn read_model(path: &Path) -> FakeResult<FakeModel> {
    let bytes = std::fs::read(path).map_err(|error| {
        FakeError::InvalidArgument(format!("read model {}: {error}", path.display()))
    })?;
    let file: ModelFile = serde_json::from_slice(&bytes).map_err(|error| {
        FakeError::InvalidArgument(format!("{} is not a fake model: {error}", path.display()))
    })?;
    if file.kapsl_fake_model != 1 || file.output_name.is_empty() {
        return Err(FakeError::InvalidArgument(format!(
            "{} is not a version 1 fake model",
            path.display()
        )));
    }
    Ok(FakeModel {
        output_name: file.output_name,
        weight_bytes: file.weight_bytes,
    })
}

fn weights_report(model: &FakeModel) -> MemoryReport {
    MemoryReport::single(
        "fake-weights",
        MemoryDomain::Host,
        MemoryAllocationClass::PersistentWeights,
        model.weight_bytes,
    )
}

#[derive(Default)]
struct State {
    model: Option<FakeModel>,
    /// A model "unloaded" under [`Fault::LeakAfterUnload`].
    leaked: Option<FakeModel>,
    active: HashMap<u64, Arc<AtomicBool>>,
    /// Every request id ever started. Ids are never reused.
    seen: HashSet<u64>,
    finished: HashSet<u64>,
    requests_total: u64,
    errors_total: u64,
}

struct Shared {
    settings: Settings,
    fault: Option<Fault>,
    state: Mutex<State>,
    quiet: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// One backend instance: a model slot, live requests and their cancellation.
/// Clones share the instance.
#[derive(Clone)]
pub struct FakeBackend {
    shared: Arc<Shared>,
}

/// A started request. Dropping it marks the request finished.
pub struct Active {
    shared: Arc<Shared>,
    request_id: u64,
    cancelled: Arc<AtomicBool>,
    output_name: String,
}

impl Active {
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    pub fn output_name(&self) -> &str {
        &self.output_name
    }

    fn cancelled(&self) -> bool {
        self.shared.fault != Some(Fault::IgnoreCancel) && self.cancelled.load(Ordering::Acquire)
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        let mut state = self.shared.lock();
        state.active.remove(&self.request_id);
        state.finished.insert(self.request_id);
        self.shared.quiet.notify_all();
    }
}

impl FakeBackend {
    pub fn new(settings: Settings, fault: Option<Fault>) -> Self {
        Self {
            shared: Arc::new(Shared {
                settings,
                fault,
                state: Mutex::new(State::default()),
                quiet: Condvar::new(),
            }),
        }
    }

    pub fn fault(&self) -> Option<Fault> {
        self.shared.fault
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.shared.lock()
    }

    /// Formats `describe` reports.
    pub fn described_formats(fault: Option<Fault>) -> Vec<String> {
        let mut formats: Vec<String> = FORMATS.iter().map(|s| s.to_string()).collect();
        if fault == Some(Fault::DescribeMismatch) {
            formats.push("not-in-the-manifest".to_string());
        }
        formats
    }

    /// Estimate loading `path`. Reads the model file; allocates nothing.
    pub fn planned_memory(&self, path: &Path) -> FakeResult<MemoryReport> {
        Ok(weights_report(&read_model(path)?))
    }

    pub fn load(&self, path: &Path) -> FakeResult<()> {
        let mut state = self.lock();
        if state.model.is_some() {
            return Err(FakeError::NotReady("a model is already loaded".into()));
        }
        state.model = Some(read_model(path)?);
        state.leaked = None;
        Ok(())
    }

    /// Wait for in-flight requests, then release the model.
    pub fn unload(&self) -> FakeResult<()> {
        let mut state = self.lock();
        if state.model.is_none() {
            return Err(FakeError::NotReady("no model is loaded".into()));
        }
        state = self.wait_until(state, |state| state.active.is_empty())?;
        let model = state.model.take();
        if self.shared.fault == Some(Fault::LeakAfterUnload) {
            state.leaked = model;
        }
        Ok(())
    }

    pub fn actual_memory(&self) -> MemoryReport {
        let state = self.lock();
        state
            .model
            .as_ref()
            .or(state.leaked.as_ref())
            .map(weights_report)
            .unwrap_or_default()
    }

    /// Estimate serving `request`: a copy of its tensors.
    pub fn request_memory(&self, request: &InferenceRequest) -> MemoryReport {
        let bytes = request.input.data.len()
            + request
                .additional_inputs
                .iter()
                .map(|input| input.tensor.data.len())
                .sum::<usize>();
        MemoryReport::single(
            "fake-request",
            MemoryDomain::Host,
            MemoryAllocationClass::RequestTransient,
            bytes,
        )
    }

    pub fn model_info(&self) -> FakeResult<EngineModelInfo> {
        let state = self.lock();
        let model = state
            .model
            .as_ref()
            .ok_or_else(|| FakeError::NotReady("no model is loaded".into()))?;
        Ok(EngineModelInfo {
            input_names: vec!["input".into()],
            output_names: vec![model.output_name.clone()],
            input_shapes: vec![vec![-1]],
            output_shapes: vec![vec![-1]],
            input_dtypes: Vec::new(),
            output_dtypes: Vec::new(),
            framework: Some("kapsl-fake".into()),
            model_version: Some(PACK_VERSION.into()),
            peak_concurrency: Some(8),
        })
    }

    pub fn metrics(&self) -> EngineMetrics {
        let state = self.lock();
        let mut metrics = EngineMetrics::new();
        metrics.memory_usage = state.model.as_ref().map_or(0, |model| model.weight_bytes);
        metrics.queue_depth = state.active.len();
        metrics.error_rate = if state.requests_total == 0 {
            0.0
        } else {
            state.errors_total as f64 / state.requests_total as f64
        };
        metrics
    }

    /// The batching policy as published JSON (`kapsl-managed-abi`'s shape).
    pub fn batching_policy() -> Value {
        serde_json::json!({
            "mode": "request_coalescing",
            "max_requests": 8,
            "queue_delay_ms": null,
            "max_batched_tokens": null,
            "supports_priority": false,
        })
    }

    pub fn health(&self) -> FakeResult<()> {
        Ok(())
    }

    /// Register a request. Ids must be nonzero and new; a model must be
    /// loaded.
    pub fn begin(&self, request_id: u64) -> FakeResult<Active> {
        let mut state = self.lock();
        if request_id == 0 {
            return Err(FakeError::InvalidArgument(
                "request id 0 is reserved".into(),
            ));
        }
        if !state.seen.insert(request_id) {
            return Err(FakeError::InvalidArgument(format!(
                "request id {request_id} was already used"
            )));
        }
        let output_name = match (&state.model, self.shared.fault) {
            (Some(model), _) => model.output_name.clone(),
            (None, Some(Fault::InferBeforeLoad)) => "output".to_string(),
            (None, _) => {
                state.errors_total += 1;
                return Err(FakeError::NotReady("no model is loaded".into()));
            }
        };
        state.requests_total += 1;
        let cancelled = Arc::new(AtomicBool::new(false));
        state.active.insert(request_id, Arc::clone(&cancelled));
        Ok(Active {
            shared: Arc::clone(&self.shared),
            request_id,
            cancelled,
            output_name,
        })
    }

    /// Echo the input tensor.
    pub fn infer(
        &self,
        active: &Active,
        request: &InferenceRequest,
        host_cancelled: &dyn Fn() -> bool,
    ) -> FakeResult<BinaryTensorPacket> {
        if active.cancelled() || host_cancelled() {
            self.lock().errors_total += 1;
            return Err(FakeError::Cancelled("request cancelled".into()));
        }
        Ok(request.input.clone())
    }

    /// Stream `max_new_tokens` (or the `stream_chunks` setting) copies of the
    /// input. `on_chunk` gets the sequence number and returns false when the
    /// consumer is gone. Returns the number of chunks sent.
    pub fn stream(
        &self,
        active: &Active,
        request: &InferenceRequest,
        host_cancelled: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(u64, &BinaryTensorPacket) -> bool,
    ) -> FakeResult<u64> {
        let chunks = request
            .metadata
            .as_ref()
            .and_then(|metadata| metadata.max_new_tokens)
            .unwrap_or(self.shared.settings.stream_chunks);
        for sequence in 0..u64::from(chunks) {
            if active.cancelled() || host_cancelled() {
                self.lock().errors_total += 1;
                return Err(FakeError::Cancelled("request cancelled".into()));
            }
            if !on_chunk(sequence, &request.input) {
                return Err(FakeError::Cancelled("stream consumer went away".into()));
            }
            std::thread::sleep(Duration::from_millis(self.shared.settings.chunk_delay_ms));
        }
        Ok(u64::from(chunks))
    }

    /// Signal live requests and wait until they are quiet. Finished ids
    /// succeed; ids never started fail.
    pub fn cancel(&self, request_ids: &[u64]) -> FakeResult<()> {
        let state = self.lock();
        for id in request_ids {
            if !state.active.contains_key(id) && !state.finished.contains(id) {
                return Err(FakeError::InvalidArgument(format!(
                    "request id {id} is not a request of this instance"
                )));
            }
        }
        if self.shared.fault == Some(Fault::IgnoreCancel) {
            return Ok(());
        }
        for id in request_ids {
            if let Some(flag) = state.active.get(id) {
                flag.store(true, Ordering::Release);
            }
        }
        let ids: Vec<u64> = request_ids.to_vec();
        self.wait_until(state, move |state| {
            ids.iter().all(|id| !state.active.contains_key(id))
        })
        .map(drop)
    }

    /// Cancel every live request and wait until they are quiet (shutdown).
    pub fn cancel_all(&self) -> FakeResult<()> {
        let ids: Vec<u64> = self.lock().active.keys().copied().collect();
        if ids.is_empty() {
            return Ok(());
        }
        self.cancel(&ids)
    }

    fn wait_until<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        done: impl Fn(&State) -> bool,
    ) -> FakeResult<MutexGuard<'a, State>> {
        let deadline = std::time::Instant::now() + QUIESCE_TIMEOUT;
        while !done(&state) {
            let left = deadline.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Err(FakeError::Backend(
                    "in-flight requests did not finish in time".into(),
                ));
            }
            state = self
                .shared
                .quiet
                .wait_timeout(state, left)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kapsl_engine_api::TensorDtype;

    fn model_file(dir: &Path, body: &str) -> std::path::PathBuf {
        let path = dir.join(format!("model-{}.json", body.len()));
        std::fs::write(&path, body).unwrap();
        path
    }

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("kapsl-fake-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn request() -> InferenceRequest {
        InferenceRequest::new(
            BinaryTensorPacket::new(vec![2], TensorDtype::Utf8, b"hi".to_vec()).unwrap(),
        )
    }

    const MODEL: &str = r#"{"kapsl_fake_model":1,"output_name":"echo","weight_bytes":4096}"#;

    #[test]
    fn lifecycle_echo_and_reuse() {
        let dir = temp_dir("lifecycle");
        let model = model_file(&dir, MODEL);
        let backend = FakeBackend::new(Settings::default(), None);
        assert!(matches!(backend.begin(1), Err(FakeError::NotReady(_))));
        assert_eq!(
            backend.planned_memory(&model).unwrap().allocations[0].bytes,
            4096
        );
        assert!(backend.actual_memory().allocations.is_empty());
        backend.load(&model).unwrap();
        assert!(backend.load(&model).is_err());
        let active = backend.begin(2).unwrap();
        let output = backend.infer(&active, &request(), &|| false).unwrap();
        assert_eq!(output.data, b"hi");
        drop(active);
        assert!(matches!(
            backend.begin(2),
            Err(FakeError::InvalidArgument(_))
        ));
        backend.cancel(&[2]).unwrap();
        assert!(backend.cancel(&[99]).is_err());
        backend.unload().unwrap();
        assert!(backend.actual_memory().allocations.is_empty());
    }

    #[test]
    fn cancel_stops_a_stream_from_another_thread() {
        let dir = temp_dir("cancel");
        let model = model_file(&dir, MODEL);
        let settings = Settings {
            chunk_delay_ms: 20,
            stream_chunks: 1000,
        };
        let backend = FakeBackend::new(settings, None);
        backend.load(&model).unwrap();
        let (sent_first, first) = std::sync::mpsc::channel();
        let streamer = {
            let backend = backend.clone();
            std::thread::spawn(move || {
                let active = backend.begin(7).unwrap();
                let mut count = 0u64;
                let result = backend.stream(&active, &request(), &|| false, &mut |_, _| {
                    count += 1;
                    if count == 1 {
                        sent_first.send(()).unwrap();
                    }
                    true
                });
                (result, count)
            })
        };
        first.recv().unwrap();
        backend.cancel(&[7]).unwrap();
        let (result, count) = streamer.join().unwrap();
        assert!(matches!(result, Err(FakeError::Cancelled(_))));
        assert!(count < 1000);
    }

    #[test]
    fn settings_reject_unknown_keys_unless_faulty() {
        let options: Map<String, Value> =
            serde_json::from_str(r#"{"stream_chunks":2,"surprise":true}"#).unwrap();
        assert!(Settings::parse(&options, None).is_err());
        let settings = Settings::parse(&options, Some(Fault::AcceptUnknownSettings)).unwrap();
        assert_eq!(settings.stream_chunks, 2);
    }

    #[test]
    fn non_models_fail_to_load() {
        let dir = temp_dir("bad");
        let bad = model_file(&dir, r#"{"not":"a model"}"#);
        let backend = FakeBackend::new(Settings::default(), None);
        assert!(matches!(
            backend.load(&bad),
            Err(FakeError::InvalidArgument(_))
        ));
        assert!(backend.planned_memory(&bad).is_err());
    }
}
