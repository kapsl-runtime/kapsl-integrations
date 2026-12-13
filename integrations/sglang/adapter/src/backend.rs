//! The SGLang backend: one SGLang server per instance, started at `load`
//! and reached over loopback HTTP.
//!
//! Only the opaque tier runs here: SGLang allocates its own KV pool,
//! bounded by `--max-total-tokens`, and the engine admits it with the
//! weights at load. The elastic shared-pool tier (`live_resize`) needs a KV
//! provisioning grant that `kapsl-managed-v1` cannot carry yet, so
//! initialize refuses it as unsupported.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use kapsl_managed_adapter::child::{reserve_loopback_port, ServerProcess};
use kapsl_managed_adapter::kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, KvBackendCapabilities, MemoryReport,
};
use kapsl_managed_adapter::kapsl_managed_abi::{
    Admission, BatchingMode, BatchingPolicy, Capabilities, Descriptor, ErrorCode, Failure,
    Initialize, InstanceIdentity, Method, Output, Request, MANAGED_BACKEND_PROTOCOL_VERSION,
};
use kapsl_managed_adapter::kv::KvConnection;
use kapsl_managed_adapter::model::{model_fingerprint, model_root};
use kapsl_managed_adapter::openai::OpenAiServer;
use kapsl_managed_adapter::placement::{check_admission, cuda_devices, cuda_visibility};
use kapsl_managed_adapter::{failure, Backend, Cancellation, StreamSink};

use crate::environment::find_certified_python;
use crate::launch::{opaque_participant_config, Launch};
use crate::memory;
use crate::settings::SglangSettings;

/// The pack id.
pub const BACKEND: &str = "sglang";
/// The only profile the pack serves: CUDA 13.0, named as the engine's
/// backend index names the SGLang pack.
pub const PACK_PROFILE: &str = "cu130";
/// The pack version; the packager writes the same value.
pub const PACK_VERSION: &str = env!("CARGO_PKG_VERSION");
const HEALTH_PATH: &str = "/health";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// How long SGLang gets to exit after SIGTERM before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);
const NO_SHARED_POOL: &str = "elastic KV (metadata.serving.kv.live_resize, or live_resize in the SGLang settings) needs a KV provisioning grant from the engine, which a managed SGLang adapter cannot receive yet; turn it off to run SGLang with its own KV pool";

/// Finds the certified Python at initialize; replaced in tests.
pub type FindPython = dyn Fn() -> Result<PathBuf, String> + Send + Sync;

pub struct SglangBackend {
    find_python: Arc<FindPython>,
    runtime_dir: PathBuf,
    configured: Mutex<Option<Arc<Configured>>>,
    loaded: Mutex<Option<Arc<Loaded>>>,
}

struct Configured {
    owner: InstanceIdentity,
    settings: SglangSettings,
    device_id: usize,
    manifest: serde_json::Value,
    served_model_name: String,
    kv: KvConnection,
    /// The KV pool in tokens (`--max-total-tokens`).
    pool_tokens: u64,
    python: PathBuf,
    cuda_visible_devices: String,
}

struct Loaded {
    server: Arc<ServerProcess>,
    openai: OpenAiServer,
    report: MemoryReport,
}

impl SglangBackend {
    /// The backend as the pack runs it, with its files in the working
    /// directory.
    pub fn from_environment() -> Result<Self, String> {
        let runtime_dir = std::env::current_dir()
            .map_err(|error| format!("read the adapter's working directory: {error}"))?;
        Ok(Self::new(Arc::new(find_certified_python), runtime_dir))
    }

    pub fn new(find_python: Arc<FindPython>, runtime_dir: PathBuf) -> Self {
        Self {
            find_python,
            runtime_dir,
            configured: Mutex::new(None),
            loaded: Mutex::new(None),
        }
    }

    fn configured(&self) -> Result<Arc<Configured>, Failure> {
        lock(&self.configured)
            .clone()
            .ok_or_else(|| failure(ErrorCode::NotReady, "the SGLang backend is not initialized"))
    }

    fn loaded(&self) -> Result<Arc<Loaded>, Failure> {
        lock(&self.loaded)
            .clone()
            .ok_or_else(|| failure(ErrorCode::NotReady, "no model is loaded"))
    }

    fn planned(&self, config: &Configured, model_path: &Path) -> Result<MemoryReport, Failure> {
        if !model_path.exists() {
            return Err(invalid(format!(
                "model path {} does not exist",
                model_path.display()
            )));
        }
        memory::planned_memory(
            model_root(model_path),
            config.pool_tokens,
            config.settings.kv_pool_bytes,
            config.device_id,
            &config.owner,
        )
        .map_err(invalid)
    }

    async fn stop(&self) {
        let loaded = lock(&self.loaded).take();
        if let Some(loaded) = loaded {
            let server = loaded.server.clone();
            let _ = tokio::task::spawn_blocking(move || server.stop(STOP_GRACE)).await;
        }
    }

    async fn launch(
        &self,
        config: &Configured,
        model_root: &Path,
        participant_config: &str,
        report: MemoryReport,
    ) -> Result<(), Failure> {
        let port = reserve_loopback_port().map_err(backend_error)?;
        let launch = Launch {
            python: &config.python,
            model_root,
            served_model_name: &config.served_model_name,
            port,
            max_total_tokens: config.pool_tokens,
            context_length: config.settings.context_length,
            cuda_visible_devices: &config.cuda_visible_devices,
            participant_config,
        };
        let mut command = launch.command().map_err(backend_error)?;
        let log_path = self.runtime_dir.join("sglang.log");
        let server = ServerProcess::spawn("SGLang", &mut command, &log_path)
            .map(Arc::new)
            .map_err(|error| backend_error(format!("start SGLang: {error}")))?;
        let openai = OpenAiServer::new(
            &format!("http://127.0.0.1:{port}"),
            &config.served_model_name,
        )
        .map_err(|error| backend_error(format!("connect to SGLang: {error}")))?;
        if let Err(failure) = server
            .wait_ready(&openai, HEALTH_PATH, config.settings.startup_timeout)
            .await
        {
            let stopping = server.clone();
            let _ = tokio::task::spawn_blocking(move || stopping.stop(STOP_GRACE)).await;
            return Err(failure);
        }
        eprintln!(
            "SGLang adapter: model {} is ready on port {port} with a {}-token KV pool",
            config.served_model_name, config.pool_tokens
        );
        *lock(&self.loaded) = Some(Arc::new(Loaded {
            server,
            openai,
            report,
        }));
        Ok(())
    }
}

impl Backend for SglangBackend {
    fn descriptor(&self) -> Descriptor {
        use Method::*;
        Descriptor {
            schema_version: 1,
            protocol_version: MANAGED_BACKEND_PROTOCOL_VERSION,
            execution_mode: "managed".to_string(),
            backend: BACKEND.to_string(),
            profile: PACK_PROFILE.to_string(),
            pack_version: PACK_VERSION.to_string(),
            formats: vec!["safetensors".to_string()],
            model_types: Vec::new(),
            tasks: vec!["generate".to_string()],
            capabilities: Capabilities {
                batching: false,
                streaming: true,
                cancellation: true,
                memory_reporting: true,
                concurrent_inference: true,
                openai_wire: true,
                kv_participation: true,
            },
            methods: [
                Describe,
                Initialize,
                PlannedMemory,
                Load,
                PlannedRequestMemory,
                Infer,
                InferStream,
                Cancel,
                ActualMemory,
                Metrics,
                ModelInfo,
                BatchingPolicy,
                KvCapabilities,
                KvTopology,
                Health,
                Unload,
                Shutdown,
            ]
            .into_iter()
            .collect(),
        }
    }

    async fn initialize(&self, owner: InstanceIdentity, config: Initialize) -> Result<(), Failure> {
        if config.backend != BACKEND || config.profile != PACK_PROFILE {
            return Err(invalid(format!(
                "this adapter is {BACKEND}/{PACK_PROFILE}, not {}/{}",
                config.backend, config.profile
            )));
        }
        let device_ids = cuda_devices(&config, "SGLang")?;
        let [device_id] = device_ids[..] else {
            return Err(invalid(format!(
                "SGLang runs one scheduler rank on one CUDA device; {} were assigned",
                device_ids.len()
            )));
        };
        let settings = SglangSettings::from_options(&config.options).map_err(invalid)?;
        let kv = KvConnection::from_initialize(config.kv_connection.as_ref(), "SGLang")
            .map_err(invalid)?;
        // The engine's switch and the 0.3.2 spelling in the settings ask
        // for the same thing.
        if settings.live_resize.is_some() || kv.live_resize.is_some() {
            return Err(failure(ErrorCode::Unsupported, NO_SHARED_POOL));
        }
        let pool_tokens = settings
            .pool_tokens(kv.target_concurrency)
            .map_err(invalid)?;
        let served_model_name = config
            .manifest
            .get("project_name")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| invalid("the model manifest has no project_name".to_string()))?
            .to_string();
        let inherited = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let cuda_visible_devices =
            cuda_visibility(&device_ids, inherited.as_deref()).map_err(invalid)?;
        let find_python = self.find_python.clone();
        let python = blocking(move || find_python())
            .await?
            .map_err(backend_error)?;
        *lock(&self.configured) = Some(Arc::new(Configured {
            owner,
            settings,
            device_id,
            manifest: config.manifest,
            served_model_name,
            kv,
            pool_tokens,
            python,
            cuda_visible_devices,
        }));
        Ok(())
    }

    async fn planned_memory(&self, model_path: String) -> Result<MemoryReport, Failure> {
        let config = self.configured()?;
        self.planned(&config, Path::new(&model_path))
    }

    async fn planned_request_memory(&self, _request: Request) -> Result<MemoryReport, Failure> {
        // A request's KV lives in the pool the load was admitted with.
        Ok(MemoryReport::default())
    }

    async fn load(&self, model_path: String, admission: Admission) -> Result<(), Failure> {
        let config = self.configured()?;
        let model_path = PathBuf::from(model_path);
        let planned = self.planned(&config, &model_path)?;
        check_admission(&planned, &admission.limits)?;
        let model_root = model_root(&model_path).to_path_buf();
        if !model_root.join("config.json").is_file() {
            return Err(invalid(format!(
                "SGLang needs a Hugging Face model directory with config.json; {} has none",
                model_root.display()
            )));
        }
        let fingerprint = model_fingerprint(&config.manifest, &model_root).map_err(invalid)?;
        let participant_config =
            opaque_participant_config(&config.kv, &fingerprint, config.device_id)
                .map_err(backend_error)?;
        eprintln!(
            "[sglang-memory] model={} device={} tier=opaque pool_tokens={} planned_bytes={}",
            config.served_model_name,
            config.device_id,
            config.pool_tokens,
            planned
                .allocations
                .iter()
                .map(|allocation| allocation.bytes)
                .fold(0usize, usize::saturating_add),
        );
        self.launch(&config, &model_root, &participant_config, planned)
            .await
    }

    async fn infer(
        &self,
        request: Request,
        _admission: Admission,
        cancel: Cancellation,
    ) -> Result<Output, Failure> {
        self.loaded()?.openai.infer(request, cancel).await
    }

    async fn infer_stream(
        &self,
        request: Request,
        _admission: Admission,
        sink: StreamSink,
        cancel: Cancellation,
    ) -> Result<(), Failure> {
        self.loaded()?
            .openai
            .infer_stream(request, &sink, cancel)
            .await
    }

    async fn actual_memory(&self) -> Result<MemoryReport, Failure> {
        Ok(lock(&self.loaded)
            .as_ref()
            .map(|loaded| loaded.report.clone())
            .unwrap_or_default())
    }

    async fn metrics(&self) -> Result<EngineMetrics, Failure> {
        let loaded = lock(&self.loaded).clone();
        let Some(loaded) = loaded else {
            return Ok(EngineMetrics::default());
        };
        let counters = loaded.openai.counters();
        Ok(EngineMetrics {
            memory_usage: loaded
                .report
                .allocations
                .iter()
                .map(|allocation| allocation.bytes)
                .fold(0, usize::saturating_add),
            batch_size: self.batching_policy().max_requests,
            error_rate: if counters.requests == 0 {
                0.0
            } else {
                counters.errors as f64 / counters.requests as f64
            },
            generated_tokens_total: counters.generated_tokens,
            ..Default::default()
        })
    }

    async fn model_info(&self) -> Result<EngineModelInfo, Failure> {
        Ok(EngineModelInfo {
            input_names: Vec::new(),
            output_names: Vec::new(),
            input_shapes: Vec::new(),
            output_shapes: Vec::new(),
            input_dtypes: Vec::new(),
            output_dtypes: Vec::new(),
            framework: Some(BACKEND.to_string()),
            model_version: None,
            peak_concurrency: None,
        })
    }

    /// SGLang allocates and lays out its own pool. The engine sees how
    /// large the pool is and how long it lives, not its layout, so
    /// `kv_topology` has none to give (CONTRACT.md section 7).
    async fn kv_capabilities(&self) -> Result<KvBackendCapabilities, Failure> {
        Ok(KvBackendCapabilities::opaque_connected())
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let max_requests = lock(&self.configured)
            .as_ref()
            .and_then(|config| config.kv.target_concurrency)
            .unwrap_or(1)
            .max(1);
        BatchingPolicy {
            mode: BatchingMode::Delegated,
            max_requests,
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: true,
        }
    }

    async fn health(&self) -> (bool, String) {
        let loaded = lock(&self.loaded).clone();
        let Some(loaded) = loaded else {
            return (true, "no model is loaded".to_string());
        };
        match loaded.server.exited() {
            Ok(Some(status)) => {
                return (
                    false,
                    format!(
                        "SGLang exited ({status}); see {}",
                        loaded.server.log_path().display()
                    ),
                )
            }
            Ok(None) => {}
            Err(error) => return (false, format!("check SGLang: {error}")),
        }
        match loaded.openai.probe(HEALTH_PATH, HEALTH_TIMEOUT).await {
            Ok(()) => (true, "serving".to_string()),
            Err(error) => (false, format!("SGLang does not answer: {error}")),
        }
    }

    async fn unload(&self) -> Result<(), Failure> {
        self.stop().await;
        Ok(())
    }

    async fn shutdown(&self) {
        self.stop().await;
    }
}

/// Runs blocking work (the Python probe) off the protocol loop.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Failure> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| backend_error(format!("a blocking task failed: {error}")))
}

fn invalid(message: impl Into<String>) -> Failure {
    failure(ErrorCode::InvalidArgument, message)
}

fn backend_error(message: impl Into<String>) -> Failure {
    failure(ErrorCode::BackendError, message)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[cfg(test)]
mod tests;
