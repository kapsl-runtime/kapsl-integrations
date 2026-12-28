//! Fake managed backend pack: `kapsl-managed-v1` over the shared fake backend.
//!
//! Commands arrive on stdin, responses and stream events leave on stdout, logs
//! go to stderr. Inference, streaming and cancellation run on worker threads
//! so the command reader stays responsive, as the protocol requires.

use std::collections::HashSet;
use std::io::{self, Write as _};
use std::path::Path;
use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use kapsl_engine_api::{InferenceRequest, MemoryDomain, MemoryReport};
use kapsl_fake_backend::{
    FakeBackend, FakeError, Fault, Settings, Workspace, MANAGED_BACKEND, MODEL_TYPES, PACK_VERSION,
    PROFILE, TASKS, WORKSPACE_ID, WORKSPACE_STEPS,
};
use kapsl_managed_abi::{
    read_frame, write_frame, Capabilities, Command, Descriptor, ElasticAllocation, Envelope,
    ErrorCode, Failure, Input, InstanceIdentity, Method, Output, Request, Response, ResultItem,
    MANAGED_BACKEND_PROTOCOL_VERSION,
};

const PROTOCOL_ARGUMENT: &str = "--kapsl-managed-protocol=1";

/// Writes whole frames for one owner. Clones share stdout.
#[derive(Clone)]
struct Out {
    stdout: Arc<Mutex<io::Stdout>>,
    owner: InstanceIdentity,
}

impl Out {
    fn send(&self, id: u64, response: Response) {
        let mut stdout = self
            .stdout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let envelope = Envelope::new(self.owner.clone(), id, response);
        if let Err(error) = write_frame(&mut *stdout, &envelope) {
            eprintln!("fake-managed: cannot write a response: {error}");
            std::process::exit(3);
        }
    }

    fn fail(&self, id: u64, code: ErrorCode, message: impl Into<String>) {
        self.send(
            id,
            Response::Error {
                error: Failure {
                    code,
                    message: message.into(),
                },
            },
        );
    }

    fn reply(&self, id: u64, outcome: Result<Response, Failure>) {
        match outcome {
            Ok(response) => self.send(id, response),
            Err(error) => self.send(id, Response::Error { error }),
        }
    }
}

fn failure(error: FakeError) -> Failure {
    let code = match error {
        FakeError::InvalidArgument(_) => ErrorCode::InvalidArgument,
        FakeError::NotReady(_) => ErrorCode::NotReady,
        FakeError::ResourceExhausted(_) => ErrorCode::ResourceExhausted,
        FakeError::Cancelled(_) => ErrorCode::Cancelled,
        FakeError::Backend(_) => ErrorCode::BackendError,
    };
    Failure {
        code,
        message: error.to_string(),
    }
}

fn descriptor(fault: Option<Fault>) -> Descriptor {
    use Method::*;
    Descriptor {
        schema_version: 1,
        protocol_version: MANAGED_BACKEND_PROTOCOL_VERSION,
        execution_mode: "managed".into(),
        backend: MANAGED_BACKEND.into(),
        profile: PROFILE.into(),
        pack_version: PACK_VERSION.into(),
        formats: FakeBackend::described_formats(fault),
        model_types: MODEL_TYPES.iter().map(|s| s.to_string()).collect(),
        tasks: TASKS.iter().map(|s| s.to_string()).collect(),
        capabilities: Capabilities {
            batching: true,
            streaming: true,
            cancellation: true,
            memory_reporting: true,
            concurrent_inference: true,
            openai_wire: false,
            kv_participation: false,
            elastic_memory: true,
        },
        methods: [
            Describe,
            Initialize,
            PlannedMemory,
            Load,
            PlannedRequestMemory,
            Infer,
            InferBatch,
            InferStream,
            Cancel,
            ActualMemory,
            MemoryDemand,
            ResizeMemory,
            Metrics,
            ModelInfo,
            BatchingPolicy,
            Health,
            Unload,
            Shutdown,
        ]
        .into(),
    }
}

fn tensors(request: &Request) -> Result<InferenceRequest, Failure> {
    match &request.input {
        Input::Tensors(request) => Ok(request.clone()),
        Input::OpenaiWire(_) => Err(Failure {
            code: ErrorCode::Unsupported,
            message: "this pack does not declare openai_wire".into(),
        }),
    }
}

fn total_bytes(report: &MemoryReport) -> usize {
    report
        .allocations
        .iter()
        .map(|allocation| allocation.bytes)
        .sum()
}

#[derive(Default)]
struct Adapter {
    fault: Option<Fault>,
    backend: Option<FakeBackend>,
    workers: Vec<JoinHandle<()>>,
    command_ids: HashSet<u64>,
}

impl Adapter {
    fn backend(&self, out: &Out, id: u64) -> Option<FakeBackend> {
        if self.backend.is_none() {
            out.fail(id, ErrorCode::NotReady, "initialize the adapter first");
        }
        self.backend.clone()
    }

    fn spawn(&mut self, work: impl FnOnce() + Send + 'static) {
        self.workers.retain(|worker| !worker.is_finished());
        self.workers.push(std::thread::spawn(work));
    }

    /// Cancel live work, wait for the workers and release the model.
    fn stop(&mut self) {
        if let Some(backend) = &self.backend {
            let _ = backend.cancel_all();
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        if let Some(backend) = &self.backend {
            let _ = backend.unload();
        }
    }

    fn handle(&mut self, out: &Out, id: u64, command: Command) {
        match command {
            Command::Describe => out.send(
                id,
                Response::Descriptor {
                    descriptor: descriptor(self.fault),
                },
            ),
            Command::Initialize { config } => {
                if self.backend.is_some() {
                    return out.fail(id, ErrorCode::NotReady, "already initialized");
                }
                if config.backend != MANAGED_BACKEND
                    || config.profile != PROFILE
                    || config.pack_version != PACK_VERSION
                {
                    return out.fail(
                        id,
                        ErrorCode::InvalidArgument,
                        format!("this adapter is {MANAGED_BACKEND}/{PROFILE} {PACK_VERSION}"),
                    );
                }
                if config.devices.iter().any(|device| device.kind != "cpu") {
                    return out.fail(id, ErrorCode::InvalidArgument, "this pack runs on cpu only");
                }
                let elastic =
                    config.elastic_memory && self.fault != Some(Fault::IgnoreElasticSwitch);
                let workspace = if elastic {
                    Workspace::Elastic
                } else {
                    Workspace::Fixed
                };
                let options: serde_json::Map<String, serde_json::Value> =
                    config.options.into_iter().collect();
                match Settings::parse(&options, self.fault) {
                    Ok(settings) => {
                        self.backend = Some(FakeBackend::new(settings, workspace, self.fault));
                        out.send(id, Response::Ack);
                    }
                    Err(error) => out.reply(id, Err(failure(error))),
                }
            }
            Command::PlannedMemory { model_path } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let report = backend.planned_memory(Path::new(&model_path));
                out.reply(
                    id,
                    report
                        .map(|report| Response::Memory { report })
                        .map_err(failure),
                );
            }
            Command::Load {
                model_path,
                admission,
            } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let outcome = backend
                    .planned_memory(Path::new(&model_path))
                    .map_err(failure)
                    .and_then(|planned| {
                        if total_bytes(&planned) > total_bytes(&admission.limits) {
                            return Err(Failure {
                                code: ErrorCode::ResourceExhausted,
                                message: "the model needs more memory than the grant admits".into(),
                            });
                        }
                        backend.load(Path::new(&model_path)).map_err(failure)
                    });
                out.reply(id, outcome.map(|()| Response::Ack));
            }
            Command::PlannedRequestMemory { request } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let outcome = tensors(&request).map(|request| Response::Memory {
                    report: backend.request_memory(&request),
                });
                out.reply(id, outcome);
            }
            Command::Infer { request, .. } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let input = match tensors(&request) {
                    Ok(input) => input,
                    Err(error) => return out.reply(id, Err(error)),
                };
                // Register before returning to the reader, so a cancel that
                // follows finds the request.
                let active = match backend.begin(request.request_id) {
                    Ok(active) => active,
                    Err(error) => return out.reply(id, Err(failure(error))),
                };
                let out = out.clone();
                self.spawn(move || {
                    let outcome = backend
                        .infer(&active, &input, &|| false)
                        .map(|tensor| Response::Result {
                            result: ResultItem {
                                request_id: active.request_id(),
                                output: Output::Tensor(tensor),
                            },
                        })
                        .map_err(failure);
                    out.reply(id, outcome);
                    drop(active);
                });
            }
            Command::InferBatch { requests, .. } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let mut work = Vec::with_capacity(requests.len());
                for request in &requests {
                    let input = match tensors(request) {
                        Ok(input) => input,
                        Err(error) => return out.reply(id, Err(error)),
                    };
                    match backend.begin(request.request_id) {
                        Ok(active) => work.push((active, input)),
                        Err(error) => return out.reply(id, Err(failure(error))),
                    }
                }
                let out = out.clone();
                self.spawn(move || {
                    let outcome: Result<Vec<ResultItem>, Failure> = work
                        .iter()
                        .map(|(active, input)| {
                            backend
                                .infer(active, input, &|| false)
                                .map(|tensor| ResultItem {
                                    request_id: active.request_id(),
                                    output: Output::Tensor(tensor),
                                })
                                .map_err(failure)
                        })
                        .collect();
                    out.reply(id, outcome.map(|results| Response::BatchResult { results }));
                    drop(work);
                });
            }
            Command::InferStream { request, .. } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let input = match tensors(&request) {
                    Ok(input) => input,
                    Err(error) => return out.reply(id, Err(error)),
                };
                let active = match backend.begin(request.request_id) {
                    Ok(active) => active,
                    Err(error) => return out.reply(id, Err(failure(error))),
                };
                let out = out.clone();
                let skip = backend.fault() == Some(Fault::StreamOrder);
                self.spawn(move || {
                    let request_id = active.request_id();
                    let mut next_sequence = 0u64;
                    let outcome = backend.stream(&active, &input, &|| false, &mut |_, tensor| {
                        out.send(
                            id,
                            Response::StreamChunk {
                                request_id,
                                sequence: next_sequence,
                                output: Output::Tensor(tensor.clone()),
                            },
                        );
                        // Fault: leave a gap after the first chunk.
                        next_sequence += if skip && next_sequence == 0 { 2 } else { 1 };
                        true
                    });
                    out.send(
                        id,
                        Response::StreamEnd {
                            request_id,
                            next_sequence,
                            error: outcome.err().map(failure),
                        },
                    );
                    drop(active);
                });
            }
            Command::Cancel { request_ids } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let out = out.clone();
                self.spawn(move || {
                    let outcome = backend
                        .cancel(&request_ids)
                        .map(|()| Response::Cancelled { request_ids })
                        .map_err(failure);
                    out.reply(id, outcome);
                });
            }
            Command::ActualMemory => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                out.send(
                    id,
                    Response::Memory {
                        report: backend.actual_memory(),
                    },
                );
            }
            Command::MemoryDemand => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let allocations = backend.memory_demand().map(|demand| ElasticAllocation {
                    allocation_id: WORKSPACE_ID.into(),
                    domain: MemoryDomain::Host,
                    steps: WORKSPACE_STEPS.to_vec(),
                    held: demand.held,
                    required: demand.required,
                    wanted: demand.wanted,
                });
                out.send(
                    id,
                    Response::MemoryDemand {
                        allocations: allocations.into_iter().collect(),
                    },
                );
            }
            Command::ResizeMemory { admission } => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let out = out.clone();
                // A shrink waits for running requests; the reader must not.
                self.spawn(move || {
                    let outcome = backend
                        .resize(&admission.limits)
                        .map(|report| Response::Memory { report })
                        .map_err(failure);
                    out.reply(id, outcome);
                });
            }
            Command::Metrics => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                out.send(
                    id,
                    Response::Metrics {
                        metrics: backend.metrics(),
                    },
                );
            }
            Command::ModelInfo => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                let outcome = backend
                    .model_info()
                    .map(|model_info| Response::ModelInfo { model_info })
                    .map_err(failure);
                out.reply(id, outcome);
            }
            Command::BatchingPolicy => {
                let policy = serde_json::from_value(FakeBackend::batching_policy())
                    .expect("the fake's batching policy is valid");
                out.send(id, Response::BatchingPolicy { policy });
            }
            Command::KvCapabilities | Command::KvTopology => out.fail(
                id,
                ErrorCode::Unsupported,
                "this pack does not declare kv_participation",
            ),
            Command::Health => out.send(
                id,
                Response::Health {
                    healthy: true,
                    details: "ok".into(),
                },
            ),
            Command::Unload => {
                let Some(backend) = self.backend(out, id) else {
                    return;
                };
                out.reply(
                    id,
                    backend.unload().map(|()| Response::Ack).map_err(failure),
                );
            }
            Command::Shutdown => {
                self.stop();
                out.send(id, Response::Ack);
            }
        }
    }
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments != [PROTOCOL_ARGUMENT] {
        eprintln!("usage: kapsl-fake-managed-pack {PROTOCOL_ARGUMENT}");
        return ExitCode::from(2);
    }
    let stdout = Arc::new(Mutex::new(io::stdout()));
    let mut adapter = Adapter {
        fault: Fault::from_env(),
        ..Adapter::default()
    };
    let mut owner: Option<Out> = None;
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    loop {
        let message = match read_frame::<Command>(&mut reader) {
            Ok(Some(message)) => message,
            Ok(None) => {
                // The host went away: clean up and exit.
                adapter.stop();
                return ExitCode::SUCCESS;
            }
            Err(error) => {
                eprintln!("fake-managed: protocol error: {error}");
                adapter.stop();
                return ExitCode::from(4);
            }
        };
        // The first message binds this process to its owner.
        let out = match &owner {
            None => {
                let out = Out {
                    stdout: Arc::clone(&stdout),
                    owner: message.owner.clone(),
                };
                owner = Some(out.clone());
                out
            }
            Some(out) if out.owner == message.owner => out.clone(),
            Some(_) => {
                Out {
                    stdout: Arc::clone(&stdout),
                    owner: message.owner.clone(),
                }
                .fail(
                    message.id,
                    ErrorCode::InvalidArgument,
                    "this process belongs to another model, replica or instance",
                );
                continue;
            }
        };
        if !adapter.command_ids.insert(message.id) {
            out.fail(
                message.id,
                ErrorCode::InvalidArgument,
                "command id was already used",
            );
            continue;
        }
        if let Err(error) = message.body.validate() {
            out.fail(message.id, ErrorCode::InvalidArgument, error);
            continue;
        }
        let shutdown = matches!(message.body, Command::Shutdown);
        adapter.handle(&out, message.id, message.body);
        if shutdown {
            let _ = io::stdout().flush();
            return ExitCode::SUCCESS;
        }
    }
}
