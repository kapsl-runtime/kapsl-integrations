//! The SGLang backend: one SGLang server per instance, started at `load`
//! and reached over loopback HTTP.
//!
//! In the opaque tier SGLang allocates its own KV pool, bounded by
//! `--max-total-tokens`, and the engine admits it with the weights at load.
//! In the elastic tier (`metadata.serving.kv.live_resize`, or by default
//! for a model it saves memory for) the engine owns the pool: the adapter
//! gets the memory it starts with granted before each launch, and the engine
//! grows and shrinks it while SGLang serves.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use kapsl_kv_abi::{KvMemoryDomain, KV_MAX_POOL_STRIPES};
use kapsl_managed_adapter::child::{reserve_loopback_port, ServerProcess};
use kapsl_managed_adapter::grants::{selected_candidate, EngineKvGrants, KvGrants};
use kapsl_managed_adapter::kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, KvBackendCapabilities, MemoryReport,
};
use kapsl_managed_adapter::kapsl_managed_abi::{
    Admission, BatchingMode, BatchingPolicy, Capabilities, Descriptor, ErrorCode, Failure,
    Initialize, InstanceIdentity, Method, Output, Request, MANAGED_BACKEND_PROTOCOL_VERSION,
};
use kapsl_managed_adapter::kv::{KvConnection, LiveResize};
use kapsl_managed_adapter::model::{model_fingerprint, model_root, safetensors_bytes};
use kapsl_managed_adapter::openai::OpenAiServer;
use kapsl_managed_adapter::placement::{check_admission, cuda_devices, cuda_visibility};
use kapsl_managed_adapter::{failure, Backend, Cancellation, StreamSink};

use crate::environment::find_certified_python;
use crate::launch::{opaque_participant_config, Launch};
use crate::memory;
use crate::settings::SglangSettings;
use crate::shared_pool::{pool_bounds, saves_memory, PoolPlan};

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

/// Finds the certified Python at initialize; replaced in tests.
pub type FindPython = dyn Fn() -> Result<PathBuf, String> + Send + Sync;

pub struct SglangBackend<G> {
    grants: Arc<G>,
    find_python: Arc<FindPython>,
    runtime_dir: PathBuf,
    /// The profile of the pack that started the adapter: [`PACK_PROFILE`],
    /// unless another pack runs this one, as the pack that runs it in its
    /// container image does.
    profile: String,
    configured: Mutex<Option<Arc<Configured>>>,
    loaded: Mutex<Option<Arc<Loaded>>>,
}

/// Who owns the KV pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tier {
    /// SGLang allocates a pool of a fixed size itself.
    Opaque,
    /// The engine owns the pool and resizes it.
    Elastic,
    /// The package does not say. The model decides, when its memory is first
    /// planned: the engine admits the load with a pool or without one.
    ForTheModel,
}

impl Tier {
    fn is_elastic(self) -> bool {
        self == Self::Elastic
    }
}

#[derive(Clone)]
struct Configured {
    owner: InstanceIdentity,
    settings: SglangSettings,
    device_id: usize,
    /// The id the KV control plane knows the device by. In a container it
    /// is not the adapter's own number.
    kv_device_id: usize,
    manifest: serde_json::Value,
    served_model_name: String,
    kv: KvConnection,
    tier: Tier,
    /// The KV pool in tokens; the most an elastic pool may grow to.
    pool_tokens: u64,
    python: PathBuf,
    cuda_visible_devices: String,
}

struct Loaded {
    server: Arc<ServerProcess>,
    openai: OpenAiServer,
    report: MemoryReport,
}

/// What one launch is sized and registered with.
struct KvLaunch {
    /// The KV participant configuration, as JSON.
    participant_config: String,
    max_total_tokens: u64,
}

impl SglangBackend<EngineKvGrants> {
    /// The backend as the pack runs it, with its files in the working
    /// directory.
    pub fn from_environment() -> Result<Self, String> {
        let runtime_dir = std::env::current_dir()
            .map_err(|error| format!("read the adapter's working directory: {error}"))?;
        Ok(Self::new(
            Arc::new(EngineKvGrants),
            Arc::new(find_certified_python),
            runtime_dir,
        )
        .started_by(kapsl_managed_adapter::pack_profile(PACK_PROFILE)))
    }
}

impl<G: KvGrants> SglangBackend<G> {
    pub fn new(grants: Arc<G>, find_python: Arc<FindPython>, runtime_dir: PathBuf) -> Self {
        Self {
            grants,
            find_python,
            runtime_dir,
            profile: PACK_PROFILE.to_string(),
            configured: Mutex::new(None),
            loaded: Mutex::new(None),
        }
    }

    /// The same backend, started by the pack with this profile.
    pub fn started_by(mut self, profile: String) -> Self {
        self.profile = profile;
        self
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

    /// The configuration for the model at `model_path`, with its tier
    /// decided. The first call decides, and later ones keep to it: the
    /// engine admits the load with what was planned.
    async fn configured_for(&self, model_path: &Path) -> Result<Arc<Configured>, Failure> {
        let config = self.configured()?;
        if config.tier != Tier::ForTheModel {
            return Ok(config);
        }
        let tier = if self.suits_elastic(&config, model_root(model_path)).await {
            Tier::Elastic
        } else {
            Tier::Opaque
        };
        let decided = Arc::new(Configured {
            tier,
            ..Configured::clone(&config)
        });
        *lock(&self.configured) = Some(decided.clone());
        Ok(decided)
    }

    /// Whether a model whose package does not say gets a pool the engine can
    /// resize: where that saves memory, and only where it is sure to work.
    /// A pool cannot be smaller than one full context, so for a model with a
    /// long one SGLang's own pool is the smaller of the two.
    async fn suits_elastic(&self, config: &Configured, model_root: &Path) -> bool {
        let Ok(geometry) = memory::kv_geometry(model_root) else {
            return false;
        };
        let Some(context_length) = config
            .settings
            .context_length
            .or(geometry.max_position_embeddings)
        else {
            return false;
        };
        if !geometry.plain_attention
            || geometry.stripe_count() > u64::from(KV_MAX_POOL_STRIPES)
            || !saves_memory(context_length, config.pool_tokens)
        {
            return false;
        }
        let Ok(device_id) = u32::try_from(config.kv_device_id) else {
            return false;
        };
        // The device has to map memory in pieces, and its granularity can
        // make the smallest pool of a small model a good deal larger.
        let (grants, kv) = (self.grants.clone(), config.kv.clone());
        let domains = BTreeSet::from([KvMemoryDomain::Cuda { device_id }]);
        let alignment =
            blocking(move || grants.alignment_blocks(&kv, &domains, geometry.row_bytes)).await;
        let bounds = match alignment.and_then(|alignment| alignment) {
            Ok(alignment) => pool_bounds(alignment, context_length, config.pool_tokens),
            Err(failure) => Err(failure.message),
        };
        match bounds {
            Ok((minimum, _)) => saves_memory(minimum, config.pool_tokens),
            Err(reason) => {
                eprintln!(
                    "SGLang adapter: model {} gets a KV pool of a fixed size, because the engine cannot resize one here: {reason}",
                    config.served_model_name
                );
                false
            }
        }
    }

    fn planned(&self, config: &Configured, model_path: &Path) -> Result<MemoryReport, Failure> {
        if !model_path.exists() {
            return Err(invalid(format!(
                "model path {} does not exist",
                model_path.display()
            )));
        }
        if config.tier.is_elastic() {
            // The engine charges the pool to the KV grant of each launch.
            return safetensors_bytes(model_root(model_path))
                .and_then(|weights| {
                    memory::memory_report(weights, None, config.device_id, &config.owner)
                })
                .map_err(invalid);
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
        let configured = lock(&self.configured).clone();
        if let Some(loaded) = loaded {
            let server = loaded.server.clone();
            let _ = tokio::task::spawn_blocking(move || server.stop(STOP_GRACE)).await;
        }
        if let Some(config) = configured {
            self.cancel_grant(&config).await;
        }
    }

    /// Gives back a grant no SGLang claimed.
    async fn cancel_grant(&self, config: &Configured) {
        if config.tier.is_elastic() {
            let (grants, kv) = (self.grants.clone(), config.kv.clone());
            let _ = blocking(move || grants.cancel(&kv)).await;
        }
    }

    /// Gets the memory an elastic pool starts with granted. Every launch
    /// needs a grant of its own: SGLang's registration uses it up.
    async fn elastic_launch(
        &self,
        config: &Configured,
        model_root: &Path,
        fingerprint: &str,
    ) -> Result<KvLaunch, Failure> {
        let geometry = memory::kv_geometry(model_root).map_err(invalid)?;
        let context_length = config
            .settings
            .context_length
            .or(geometry.max_position_embeddings)
            .ok_or_else(|| {
                invalid("elastic KV for SGLang needs a context length, and config.json has no max_position_embeddings; set metadata.serving.sglang.context_length")
            })?;
        let plan = PoolPlan {
            connection: &config.kv,
            model_fingerprint: fingerprint,
            device_id: u32::try_from(config.kv_device_id).map_err(|_| {
                invalid(format!(
                    "CUDA device {} does not fit the KV contract",
                    config.kv_device_id
                ))
            })?,
            geometry: &geometry,
            context_length,
            pool_tokens: config.pool_tokens,
            target_concurrency: config
                .kv
                .target_concurrency
                .and_then(|target| u64::try_from(target).ok())
                .unwrap_or(1),
            startup_timeout: config.settings.startup_timeout,
        };
        let (grants, kv) = (self.grants.clone(), config.kv.clone());
        let domains = plan.memory_domains();
        let alignment =
            blocking(move || grants.alignment_blocks(&kv, &domains, geometry.row_bytes)).await??;
        let request = plan.grant_request(alignment).map_err(invalid)?;
        let maximum = request
            .maximum_block_count
            .ok_or_else(|| backend_error("the elastic KV plan has no maximum"))?;
        let (grants, kv, asked) = (self.grants.clone(), config.kv.clone(), request.clone());
        let grant = blocking(move || grants.reserve(&kv, &asked)).await??;
        let launch = selected_candidate(&request, &grant).and_then(|selected| {
            let participant_config = plan
                .participant_config(&grant.proof)
                .map_err(backend_error)?;
            eprintln!(
                "[sglang-memory] model={} device={} tier=shared_pool stripes={} bytes_per_token={} minimum_tokens={} maximum_tokens={maximum} alignment_tokens={alignment}",
                config.served_model_name,
                config.device_id,
                geometry.stripe_count(),
                geometry.bytes_per_token,
                selected.block_count,
            );
            Ok(KvLaunch {
                participant_config,
                // SGLang adds its padding page itself.
                max_total_tokens: maximum - memory::KV_PADDING_TOKENS,
            })
        });
        if launch.is_err() {
            self.cancel_grant(config).await;
        }
        launch
    }

    async fn launch(
        &self,
        config: &Configured,
        model_root: &Path,
        kv: &KvLaunch,
        report: MemoryReport,
    ) -> Result<(), Failure> {
        let port = reserve_loopback_port().map_err(backend_error)?;
        let launch = Launch {
            python: &config.python,
            model_root,
            served_model_name: &config.served_model_name,
            port,
            max_total_tokens: kv.max_total_tokens,
            context_length: config.settings.context_length,
            cuda_visible_devices: &config.cuda_visible_devices,
            participant_config: &kv.participant_config,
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
            "SGLang adapter: model {} is ready on port {port} with {} {} KV tokens",
            config.served_model_name,
            if config.tier.is_elastic() {
                "up to"
            } else {
                "a pool of"
            },
            kv.max_total_tokens
        );
        *lock(&self.loaded) = Some(Arc::new(Loaded {
            server,
            openai,
            report,
        }));
        Ok(())
    }
}

impl<G: KvGrants> Backend for SglangBackend<G> {
    fn descriptor(&self) -> Descriptor {
        use Method::*;
        Descriptor {
            schema_version: 1,
            protocol_version: MANAGED_BACKEND_PROTOCOL_VERSION,
            execution_mode: "managed".to_string(),
            backend: BACKEND.to_string(),
            profile: self.profile.clone(),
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
                elastic_memory: false,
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
        if config.backend != BACKEND || config.profile != self.profile {
            return Err(invalid(format!(
                "this adapter is {BACKEND}/{}, not {}/{}",
                self.profile, config.backend, config.profile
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
        let kv_device_id = kv.device_ids(&device_ids).map_err(invalid)?[0];
        let tier = match &kv.live_resize {
            LiveResize::On(_) => Tier::Elastic,
            LiveResize::Unset if settings.kv_pool_bytes.is_none() => Tier::ForTheModel,
            LiveResize::Unset | LiveResize::Off => Tier::Opaque,
        };
        if tier.is_elastic() && settings.kv_pool_bytes.is_some() {
            return Err(invalid(
                "metadata.serving.sglang.kv_pool_bytes sizes the pool SGLang allocates itself; with elastic KV the engine sizes and owns the pool, so remove one of them",
            ));
        }
        let pool_tokens = settings
            .pool_tokens(maximum_concurrency(&kv))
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
            kv_device_id,
            manifest: config.manifest,
            served_model_name,
            kv,
            tier,
            pool_tokens,
            python,
            cuda_visible_devices,
        }));
        Ok(())
    }

    async fn planned_memory(&self, model_path: String) -> Result<MemoryReport, Failure> {
        let model_path = Path::new(&model_path);
        let config = self.configured_for(model_path).await?;
        self.planned(&config, model_path)
    }

    async fn planned_request_memory(&self, _request: Request) -> Result<MemoryReport, Failure> {
        // A request's KV lives in the pool the load was admitted with, or
        // in the one the engine owns.
        Ok(MemoryReport::default())
    }

    async fn load(&self, model_path: String, admission: Admission) -> Result<(), Failure> {
        let model_path = PathBuf::from(model_path);
        let config = self.configured_for(&model_path).await?;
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
        let kv = if config.tier.is_elastic() {
            self.elastic_launch(&config, &model_root, &fingerprint)
                .await?
        } else {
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
            KvLaunch {
                participant_config: opaque_participant_config(
                    &config.kv,
                    &fingerprint,
                    config.kv_device_id,
                )
                .map_err(backend_error)?,
                max_total_tokens: config.pool_tokens,
            }
        };
        let launched = self.launch(&config, &model_root, &kv, planned).await;
        if launched.is_err() {
            self.cancel_grant(&config).await;
        }
        launched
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

    /// In the opaque tier SGLang allocates and lays out its own pool; in the
    /// elastic tier the engine owns a pool that is mapped in pieces. Either
    /// way the plugin registers it with the KV control plane, so
    /// `kv_topology` has none to give (CONTRACT.md section 7).
    async fn kv_capabilities(&self) -> Result<KvBackendCapabilities, Failure> {
        let elastic = lock(&self.configured)
            .as_ref()
            .is_some_and(|config| config.tier.is_elastic());
        Ok(if elastic {
            KvBackendCapabilities::cuda_vmm_shared_pool()
        } else {
            KvBackendCapabilities::opaque_connected()
        })
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let max_requests = lock(&self.configured)
            .as_ref()
            .and_then(|config| maximum_concurrency(&config.kv))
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

/// The most requests at once the pool holds: what an elastic pool may grow
/// to when the package says so, else the engine's target.
fn maximum_concurrency(kv: &KvConnection) -> Option<usize> {
    kv.live_resize
        .on()
        .and_then(|live_resize| live_resize.maximum_concurrency)
        .or(kv.target_concurrency)
}

/// Runs blocking work (the Python probe, a grant) off the protocol loop.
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
