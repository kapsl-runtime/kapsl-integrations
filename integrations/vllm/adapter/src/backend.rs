//! The vLLM backend behind `kapsl-managed-v1`: initialize binds the
//! settings, devices, KV connection and certified Python; load plans the KV
//! cache, gets it granted, starts vLLM and waits until it answers; requests
//! go to its OpenAI server; unload and shutdown stop it.
//!
//! Its files (`vllm.log`, `kv-plan.json`, `kv-planner.log`) go to the
//! runtime directory, the adapter's working directory: the engine starts
//! each adapter in a private directory of its own.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use kapsl_kv_abi::KvProvisionalGrant;
use kapsl_managed_adapter::child::{reserve_loopback_port, ServerProcess};
use kapsl_managed_adapter::grants::{selected_candidate, EngineKvGrants, KvGrants};
use kapsl_managed_adapter::kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, KvBackendCapabilities, MemoryReport,
};
use kapsl_managed_adapter::kapsl_managed_abi::{
    Admission, BatchingMode, BatchingPolicy, Capabilities, Descriptor, ErrorCode, Failure,
    Initialize, InstanceIdentity, Method, Output, Request, MANAGED_BACKEND_PROTOCOL_VERSION,
};
use kapsl_managed_adapter::kv::{KvConnection, KvLiveResize, LiveResize};
use kapsl_managed_adapter::model::{model_fingerprint, model_root};
use kapsl_managed_adapter::openai::OpenAiServer;
use kapsl_managed_adapter::placement::{check_admission, cuda_devices, cuda_visibility};
use kapsl_managed_adapter::{failure, Backend, Cancellation, StreamSink};

use crate::environment::{find_certified_python, CertifiedPython};
use crate::launch::{kv_transfer_config, Launch, MemoryArgument, VMM_CONFORMANCE_ENV};
use crate::memory::{self, logged_cuda_graph_bytes};
use crate::planner::{
    align_elastic_plan, run_planner, PlanTemplate, PlannerError, PlannerInvocation,
};
use crate::settings::{KvCachePolicy, VllmSettings};

/// The pack id.
pub const BACKEND: &str = "vllm";
/// The only profile the pack serves: CUDA 13.0 with FlashAttention, named as
/// the engine's backend index names the vLLM pack.
pub const PACK_PROFILE: &str = "cu130-flash-attn";
/// The pack version; the packager writes the same value.
pub const PACK_VERSION: &str = env!("CARGO_PKG_VERSION");
const HEALTH_PATH: &str = "/health";
const HEALTH_TIMEOUT: Duration = Duration::from_secs(2);
/// How long vLLM gets to exit after SIGTERM before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);

/// Finds the certified Python at initialize; replaced in tests.
pub type FindPython = dyn Fn() -> Result<CertifiedPython, String> + Send + Sync;

pub struct VllmBackend<G> {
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

#[derive(Clone)]
struct Configured {
    owner: InstanceIdentity,
    settings: VllmSettings,
    /// The KV pool is elastic because that is the default, not because the
    /// package asks for it. A model that cannot have one gets a fixed pool.
    elastic_by_default: bool,
    device_ids: Vec<usize>,
    /// The ids the KV control plane knows `device_ids` by, in the same
    /// order. In a container they are not the adapter's own numbers.
    kv_device_ids: Vec<usize>,
    manifest: serde_json::Value,
    served_model_name: String,
    kv: KvConnection,
    python: CertifiedPython,
    cuda_visible_devices: String,
}

impl Configured {
    /// The same launch with a KV pool of a fixed size.
    fn with_fixed_pool(&self) -> Self {
        let mut fixed = self.clone();
        fixed.settings.live_resize = None;
        fixed.elastic_by_default = false;
        fixed
    }
}

/// Why a launch got no KV pool.
struct NoPool {
    failure: Failure,
    /// The same model may still get another kind of pool. Not so when the
    /// device has no room, or when the planner did not finish.
    another_kind_may_do: bool,
}

impl From<Failure> for NoPool {
    fn from(failure: Failure) -> Self {
        Self {
            another_kind_may_do: failure.code != ErrorCode::ResourceExhausted,
            failure,
        }
    }
}

impl From<PlannerError> for NoPool {
    fn from(error: PlannerError) -> Self {
        let reported = matches!(error, PlannerError::Reported(_));
        let refused = Self::from(Failure::from(error));
        Self {
            another_kind_may_do: refused.another_kind_may_do && reported,
            ..refused
        }
    }
}

struct Loaded {
    server: Arc<ServerProcess>,
    openai: OpenAiServer,
    report: MemoryReport,
}

impl VllmBackend<EngineKvGrants> {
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

impl<G: KvGrants> VllmBackend<G> {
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
            .ok_or_else(|| failure(ErrorCode::NotReady, "the vLLM backend is not initialized"))
    }

    fn loaded(&self) -> Result<Arc<Loaded>, Failure> {
        lock(&self.loaded)
            .clone()
            .ok_or_else(|| failure(ErrorCode::NotReady, "no model is loaded"))
    }

    fn planned(&self, config: &Configured, model_path: &Path) -> Result<MemoryReport, Failure> {
        memory::planned_memory(
            model_path,
            &config.device_ids,
            &config.owner,
            config.settings.uses_cuda_graphs(),
            config.settings.process_overhead_bytes,
        )
        .map_err(|message| failure(ErrorCode::InvalidArgument, message))
    }

    /// The KV transfer configuration and memory argument of this launch.
    /// An exact launch plans the cache and gets it granted first.
    async fn prepare_kv(
        &self,
        config: &Configured,
        model_root: &Path,
        fingerprint: &str,
    ) -> Result<(String, MemoryArgument), NoPool> {
        let settings = &config.settings;
        if let KvCachePolicy::LegacyFraction {
            gpu_memory_utilization,
        } = settings.kv_cache_policy
        {
            let transfer = kv_transfer_config(
                &config.kv,
                fingerprint,
                &config.kv_device_ids,
                None,
                false,
                false,
            )
            .map_err(backend_error)?;
            return Ok((
                transfer,
                MemoryArgument::LegacyFraction(gpu_memory_utilization),
            ));
        }
        let invocation = PlannerInvocation {
            model_root: model_root.to_path_buf(),
            model_fingerprint: fingerprint.to_string(),
            participant_base: config.kv.participant_base.clone(),
            // The planner labels each rank with its device, and the grant
            // request names the memory by those labels.
            device_ids: config.kv_device_ids.clone(),
            tensor_parallel_size: config.device_ids.len(),
            max_model_len: settings.max_model_len,
            resolved_target_concurrency: config.kv.target_concurrency.unwrap_or(1),
            policy: settings.kv_cache_policy.clone(),
            live_resize: settings.live_resize.clone(),
            connector_capabilities: config.python.capabilities,
            timeout: settings.startup_timeout,
            cuda_visible_devices: config.cuda_visible_devices.clone(),
            output_path: self.runtime_dir.join("kv-plan.json"),
            log_path: self.runtime_dir.join("kv-planner.log"),
        };
        let python = config.python.python.clone();
        let mut template = blocking(move || run_planner(&python, &invocation)).await??;
        if template.live_resize {
            let bytes_per_block = template
                .grant_request
                .candidates
                .first()
                .map(|candidate| candidate.bytes_per_block)
                .ok_or_else(|| backend_error("the elastic plan has no grant candidates"))?;
            let (grants, kv) = (self.grants.clone(), config.kv.clone());
            let domains = template.grant_request.memory_domains.clone();
            let alignment =
                blocking(move || grants.alignment_blocks(&kv, &domains, bytes_per_block)).await??;
            align_elastic_plan(&mut template, alignment).map_err(backend_error)?;
        }
        let (grants, kv) = (self.grants.clone(), config.kv.clone());
        let request = template.grant_request.clone();
        let grant = blocking(move || grants.reserve(&kv, &request)).await??;
        match self.exact_launch(config, fingerprint, &template, &grant) {
            Ok(prepared) => Ok(prepared),
            Err(failure) => {
                self.cancel_grants(config).await;
                Err(failure.into())
            }
        }
    }

    /// Like [`Self::prepare_kv`], with a fixed pool for a model that cannot
    /// have the elastic one it would get by default. Returns the
    /// configuration the pool was prepared for.
    ///
    /// Only before vLLM starts: once it has registered a pool, the engine
    /// grants no second one to the same replica.
    async fn prepare_kv_or_fixed(
        &self,
        config: Arc<Configured>,
        model_root: &Path,
        fingerprint: &str,
    ) -> Result<(Arc<Configured>, String, MemoryArgument), Failure> {
        let refused = match self.prepare_kv(&config, model_root, fingerprint).await {
            Ok((transfer, memory)) => return Ok((config, transfer, memory)),
            Err(refused) => refused,
        };
        if !config.elastic_by_default || !refused.another_kind_may_do {
            return Err(refused.failure);
        }
        eprintln!(
            "vLLM adapter: model {} gets a KV pool of a fixed size. A pool the engine can resize, the default on one GPU, was refused: {}. Set metadata.serving.kv.live_resize: false in the package to skip this attempt",
            config.served_model_name, refused.failure.message
        );
        let fixed = Arc::new(config.with_fixed_pool());
        let (transfer, memory) = self
            .prepare_kv(&fixed, model_root, fingerprint)
            .await
            .map_err(|refused| refused.failure)?;
        *lock(&self.configured) = Some(fixed.clone());
        Ok((fixed, transfer, memory))
    }

    /// Gives back a grant no vLLM claimed.
    async fn cancel_grants(&self, config: &Configured) {
        let (grants, kv) = (self.grants.clone(), config.kv.clone());
        let _ = blocking(move || grants.cancel(&kv)).await;
    }

    fn exact_launch(
        &self,
        config: &Configured,
        fingerprint: &str,
        template: &PlanTemplate,
        grant: &KvProvisionalGrant,
    ) -> Result<(String, MemoryArgument), Failure> {
        let selected = selected_candidate(&template.grant_request, grant)?;
        let granted_bytes = selected
            .block_count
            .checked_mul(selected.bytes_per_block)
            .ok_or_else(|| backend_error("the KV grant's bytes overflowed"))?;
        let vmm_conformance = template.live_resize
            && std::env::var(VMM_CONFORMANCE_ENV).is_ok_and(|value| value == "1");
        let transfer = kv_transfer_config(
            &config.kv,
            fingerprint,
            &config.kv_device_ids,
            Some(&grant.proof),
            template.live_resize,
            vmm_conformance,
        )
        .map_err(backend_error)?;
        if selected.effective_target_concurrency < template.target_concurrency {
            eprintln!(
                "{}",
                reduced_kv_grant_notice(
                    &config.served_model_name,
                    template.target_concurrency,
                    selected.effective_target_concurrency,
                    granted_bytes,
                    template.requested_bytes_per_rank,
                )
            );
        }
        eprintln!(
            "[vllm-memory] grant model={} desired_per_rank={} granted_per_rank={} virtual_maximum_per_rank={} minimum_per_rank={} target_concurrency={} effective_concurrency={} candidate={} generation={} live_resize={}",
            fingerprint,
            template.requested_bytes_per_rank,
            granted_bytes,
            template.maximum_bytes_per_rank,
            template.minimum_bytes_per_rank,
            template.target_concurrency,
            selected.effective_target_concurrency,
            grant.selected_candidate_index,
            grant.proof.authority_generation,
            template.live_resize,
        );
        // An elastic pool maps its virtual maximum; the grant is its
        // initial physical size.
        let launch_bytes = if template.live_resize {
            template.maximum_bytes_per_rank
        } else {
            granted_bytes
        };
        Ok((transfer, MemoryArgument::ExactBytes(launch_bytes)))
    }

    async fn stop(&self) {
        let loaded = lock(&self.loaded).take();
        let configured = lock(&self.configured).clone();
        if let Some(loaded) = loaded {
            let server = loaded.server.clone();
            let _ = tokio::task::spawn_blocking(move || server.stop(STOP_GRACE)).await;
        }
        if let Some(config) = configured {
            self.cancel_grants(&config).await;
        }
    }
}

impl<G: KvGrants> Backend for VllmBackend<G> {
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
        let invalid = |message: String| failure(ErrorCode::InvalidArgument, message);
        if config.backend != BACKEND || config.profile != self.profile {
            return Err(invalid(format!(
                "this adapter is {BACKEND}/{}, not {}/{}",
                self.profile, config.backend, config.profile
            )));
        }
        let device_ids = cuda_devices(&config, "vLLM")?;
        let parsed = VllmSettings::from_options(&config.options, |name| std::env::var(name).ok())
            .map_err(invalid)?;
        for warning in &parsed.warnings {
            eprintln!("vLLM adapter: {warning}");
        }
        let mut settings = parsed.settings;
        let kv = KvConnection::from_initialize(config.kv_connection.as_ref(), "vLLM")
            .map_err(invalid)?;
        let kv_device_ids = kv.device_ids(&device_ids).map_err(invalid)?;
        if matches!(
            settings.kv_cache_policy,
            KvCachePolicy::Auto {
                target_concurrency: None,
                ..
            }
        ) && kv.target_concurrency.is_none()
        {
            return Err(invalid(
                "automatic KV sizing needs a target concurrency: the engine sends none, so set kv_cache.target_concurrency".to_string(),
            ));
        }
        let engine_target = kv.target_concurrency.unwrap_or(1);
        if let LiveResize::On(live_resize) = &kv.live_resize {
            settings
                .take_engine_live_resize(live_resize, engine_target)
                .map_err(invalid)?;
        }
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
        let elastic_by_default = kv.live_resize == LiveResize::Unset
            && settings.elastic_by_default(device_ids.len(), python.capabilities);
        if elastic_by_default {
            settings
                .take_engine_live_resize(&KvLiveResize::default(), engine_target)
                .map_err(invalid)?;
        }
        *lock(&self.configured) = Some(Arc::new(Configured {
            owner,
            settings,
            elastic_by_default,
            device_ids,
            kv_device_ids,
            manifest: config.manifest,
            served_model_name,
            kv,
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
        // A request's KV lives in the pool the load was granted.
        Ok(MemoryReport::default())
    }

    async fn load(&self, model_path: String, admission: Admission) -> Result<(), Failure> {
        let config = self.configured()?;
        let model_path = PathBuf::from(model_path);
        let planned = self.planned(&config, &model_path)?;
        check_admission(&planned, &admission.limits)?;
        let model_root = model_root(&model_path).to_path_buf();
        if !model_root.join("config.json").is_file() {
            return Err(failure(
                ErrorCode::InvalidArgument,
                format!(
                    "vLLM needs a Hugging Face model directory with config.json; {} has none",
                    model_root.display()
                ),
            ));
        }
        let fingerprint = model_fingerprint(&config.manifest, &model_root)
            .map_err(|message| failure(ErrorCode::InvalidArgument, message))?;
        let (config, transfer, memory) = self
            .prepare_kv_or_fixed(config, &model_root, &fingerprint)
            .await?;
        let launched = self
            .launch(&config, &model_root, &transfer, memory, planned)
            .await;
        if launched.is_err() {
            self.cancel_grants(&config).await;
            if config.elastic_by_default {
                eprintln!(
                    "vLLM adapter: model {} was started with a KV pool the engine can resize, the default on one GPU. If that is why it failed, set metadata.serving.kv.live_resize: false in the package",
                    config.served_model_name
                );
            }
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

    /// vLLM's cache is a pool the engine owns. An elastic pool is mapped in
    /// pieces, so that it can grow and shrink while it serves. Which of the
    /// two a model has by default is known once it is loaded.
    /// The layout is what vLLM's connector registers with the KV control
    /// plane when the server starts, so `kv_topology` has none to give
    /// (CONTRACT.md section 7).
    async fn kv_capabilities(&self) -> Result<KvBackendCapabilities, Failure> {
        let live_resize = lock(&self.configured)
            .as_ref()
            .is_some_and(|config| config.settings.live_resize.is_some());
        Ok(if live_resize {
            KvBackendCapabilities::cuda_vmm_shared_pool()
        } else {
            KvBackendCapabilities::cuda_ipc_shared_pool()
        })
    }

    fn batching_policy(&self) -> BatchingPolicy {
        let max_requests = lock(&self.configured)
            .as_ref()
            .and_then(|config| {
                config
                    .settings
                    .live_resize
                    .as_ref()
                    .map(|live| live.maximum_concurrency)
                    .or(match config.settings.kv_cache_policy {
                        KvCachePolicy::Auto {
                            target_concurrency: Some(target),
                            ..
                        } => Some(target),
                        _ => None,
                    })
                    .or(config.kv.target_concurrency)
            })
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
                        "vLLM exited ({status}); see {}",
                        loaded.server.log_path().display()
                    ),
                )
            }
            Ok(None) => {}
            Err(error) => return (false, format!("check vLLM: {error}")),
        }
        match loaded.openai.probe(HEALTH_PATH, HEALTH_TIMEOUT).await {
            Ok(()) => (true, "serving".to_string()),
            Err(error) => (false, format!("vLLM does not answer: {error}")),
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

impl<G: KvGrants> VllmBackend<G> {
    async fn launch(
        &self,
        config: &Configured,
        model_root: &Path,
        transfer: &str,
        memory: MemoryArgument,
        report: MemoryReport,
    ) -> Result<(), Failure> {
        let port = reserve_loopback_port().map_err(backend_error)?;
        let launch = Launch {
            python: &config.python.python,
            model_root,
            served_model_name: &config.served_model_name,
            port,
            settings: &config.settings,
            capabilities: config.python.capabilities,
            tensor_parallel_size: config.device_ids.len(),
            cuda_visible_devices: &config.cuda_visible_devices,
            kv_transfer_config: transfer,
            memory,
        };
        let mut command = launch.command().map_err(backend_error)?;
        let log_path = self.runtime_dir.join("vllm.log");
        // The log is appended across launches; only this one's lines count.
        let log_start = std::fs::metadata(&log_path)
            .map(|metadata| metadata.len())
            .unwrap_or(0);
        let server = ServerProcess::spawn("vLLM", &mut command, &log_path)
            .map(Arc::new)
            .map_err(|error| backend_error(format!("start vLLM: {error}")))?;
        let openai = OpenAiServer::new(
            &format!("http://127.0.0.1:{port}"),
            &config.served_model_name,
        )
        .map_err(|error| backend_error(format!("connect to vLLM: {error}")))?;
        if let Err(failure) = server
            .wait_ready(&openai, HEALTH_PATH, config.settings.startup_timeout)
            .await
        {
            let stopping = server.clone();
            let _ = tokio::task::spawn_blocking(move || stopping.stop(STOP_GRACE)).await;
            return Err(failure);
        }
        if config.settings.uses_cuda_graphs() {
            report_cuda_graph_charge(&config.served_model_name, model_root, &log_path, log_start);
        }
        eprintln!(
            "vLLM adapter: model {} is ready on port {port}",
            config.served_model_name
        );
        *lock(&self.loaded) = Some(Arc::new(Loaded {
            server,
            openai,
            report,
        }));
        Ok(())
    }
}

/// A KV grant below the package's target concurrency used to show only in a
/// counter (engine issue #324): say so where the operator looks.
fn reduced_kv_grant_notice(
    model: &str,
    target_concurrency: u64,
    effective_concurrency: u64,
    granted_bytes: u64,
    requested_bytes: u64,
) -> String {
    format!(
        "vLLM model `{model}` starts with {granted_bytes} bytes of KV cache per device, room for {effective_concurrency} of its target {target_concurrency} concurrent max_model_len requests. It asked for {requested_bytes} bytes and the device's KV budget had no room for more. Set kv_cache.strict in the package to refuse the model instead of starting it with a smaller cache"
    )
}

/// Compares the planned CUDA graph charge with what vLLM logged for this
/// launch. Only reported: the logged figure is a free-memory difference
/// that other processes on the device can distort.
fn report_cuda_graph_charge(model: &str, model_root: &Path, log_path: &Path, log_start: u64) {
    use std::io::{Read, Seek, SeekFrom};

    let charged = memory::cuda_graph_bytes(model_root);
    let mut bytes = Vec::new();
    let read = std::fs::File::open(log_path).and_then(|mut file| {
        file.seek(SeekFrom::Start(log_start))?;
        file.read_to_end(&mut bytes)
    });
    let mib = |bytes: usize| bytes / (1024 * 1024);
    match read
        .ok()
        .and_then(|_| logged_cuda_graph_bytes(&String::from_utf8_lossy(&bytes)))
    {
        Some(logged) if logged > charged => eprintln!(
            "vLLM model {model} logged {} MiB of CUDA graph memory per device, above the {} MiB admission charged; the device budget may be overcommitted by the difference",
            mib(logged),
            mib(charged)
        ),
        Some(logged) => eprintln!(
            "vLLM model {model} logged {} MiB of CUDA graph memory per device; admission charged {} MiB",
            mib(logged),
            mib(charged)
        ),
        None => eprintln!(
            "vLLM model {model} is compiled; admission charged {} MiB of CUDA graph memory per device (vLLM logged no capture figure)",
            mib(charged)
        ),
    }
}

/// Runs blocking work (Python, the planner) off the protocol loop.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, Failure> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| backend_error(format!("a blocking task failed: {error}")))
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
