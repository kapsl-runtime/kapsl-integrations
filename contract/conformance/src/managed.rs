//! Managed transport: start the adapter, as a process or in a container, and
//! speak `kapsl-managed-v1` on its stdin and stdout.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command as Process, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, KvBackendCapabilities, KvTopology, MemoryReport,
};
use kapsl_managed_abi::{
    read_frame, write_frame, Admission, Command, Descriptor, DeviceAssignment, ElasticAllocation,
    Envelope, ErrorCode, Failure, Initialize, Input, InstanceIdentity, Output, Request, Response,
    StreamProgress,
};
use serde_json::{Map, Value};

use crate::case::Case;
use crate::container::{Container, Launcher};
use crate::manifest::{normalized, PackManifest};
use crate::report::Report;
use crate::suite::{expect_error, ok, CallError, CallResult, Ids, Instance, Kind, Pack, StreamRun};

const PROTOCOL_ARGUMENT: &str = "--kapsl-managed-protocol=1";
const CALL_TIMEOUT: Duration = Duration::from_secs(30);
const EXIT_TIMEOUT: Duration = Duration::from_secs(10);
const STDERR_LIMIT: usize = 64 * 1024;

type Route = Sender<(u64, Response)>;

fn from_failure(failure: Failure) -> CallError {
    let kind = match failure.code {
        ErrorCode::InvalidArgument => Kind::InvalidArgument,
        ErrorCode::IncompatibleProtocol => Kind::Incompatible,
        ErrorCode::Unsupported => Kind::Unsupported,
        ErrorCode::NotReady => Kind::NotReady,
        ErrorCode::ResourceExhausted => Kind::ResourceExhausted,
        ErrorCode::Cancelled => Kind::Cancelled,
        ErrorCode::BackendError => Kind::Backend,
    };
    CallError::new(kind, failure.message)
}

fn unexpected(response: &Response) -> CallError {
    let kind = serde_json::to_value(response)
        .ok()
        .and_then(|value| {
            value
                .get("kind")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .unwrap_or_else(|| "?".into());
    CallError::protocol(format!("unexpected `{kind}` response"))
}

/// One running adapter and the routing of its responses.
pub struct Client {
    /// The adapter, or the `docker` client attached to its container.
    child: Child,
    container: Option<Container>,
    stdin: Mutex<ChildStdin>,
    owner: InstanceIdentity,
    next_id: AtomicU64,
    routes: Arc<Mutex<HashMap<u64, Route>>>,
    violations: Arc<Mutex<Vec<String>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
}

impl Client {
    /// Run `start`, which connects to the adapter. `container` is the one it
    /// starts, if the adapter runs in one.
    fn spawn(mut start: Process, container: Option<Container>, instance: u64) -> CallResult<Self> {
        let mut child = start
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|error| {
                let program = start.get_program().to_string_lossy();
                CallError::protocol(format!("cannot start {program}: {error}"))
            })?;
        let owner = InstanceIdentity {
            instance_id: format!("kit-{}-{instance}", std::process::id()),
            model_id: 1,
            replica_id: 0,
        };
        let stdin = child.stdin.take().expect("piped");
        let stdout = child.stdout.take().expect("piped");
        let mut stderr_pipe = child.stderr.take().expect("piped");
        let stderr = Arc::new(Mutex::new(Vec::new()));
        {
            let stderr = Arc::clone(&stderr);
            std::thread::spawn(move || {
                let mut buffer = [0u8; 4096];
                while let Ok(read) = stderr_pipe.read(&mut buffer) {
                    if read == 0 {
                        break;
                    }
                    let mut kept = stderr.lock().unwrap_or_else(|p| p.into_inner());
                    if kept.len() < STDERR_LIMIT {
                        kept.extend_from_slice(&buffer[..read]);
                    }
                }
            });
        }
        let routes: Arc<Mutex<HashMap<u64, Route>>> = Arc::default();
        let violations: Arc<Mutex<Vec<String>>> = Arc::default();
        {
            let routes = Arc::clone(&routes);
            let violations = Arc::clone(&violations);
            let owner = owner.clone();
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut arrival = 0u64;
                loop {
                    match read_frame::<Response>(&mut reader) {
                        Ok(Some(envelope)) => {
                            arrival += 1;
                            let mut problem = None;
                            if envelope.owner != owner {
                                problem =
                                    Some(format!("message {} names another owner", envelope.id));
                            } else if let Some(route) = routes
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .get(&envelope.id)
                            {
                                let _ = route.send((arrival, envelope.body));
                            } else {
                                problem = Some(format!(
                                    "a message answers command {}, which is not waiting",
                                    envelope.id
                                ));
                            }
                            if let Some(problem) = problem {
                                violations
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .push(problem);
                            }
                        }
                        Ok(None) => break,
                        Err(error) => {
                            violations
                                .lock()
                                .unwrap_or_else(|p| p.into_inner())
                                .push(format!("unreadable frame on stdout: {error}"));
                            break;
                        }
                    }
                }
                routes.lock().unwrap_or_else(|p| p.into_inner()).clear();
            });
        }
        Ok(Self {
            child,
            container,
            stdin: Mutex::new(stdin),
            owner,
            next_id: AtomicU64::new(0),
            routes,
            violations,
            stderr,
        })
    }

    fn stderr_tail(&self) -> String {
        let stderr = self.stderr.lock().unwrap_or_else(|p| p.into_inner());
        let text = String::from_utf8_lossy(&stderr);
        let tail: String = text
            .chars()
            .rev()
            .take(400)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        if tail.trim().is_empty() {
            String::new()
        } else {
            format!(" (adapter stderr: {})", tail.trim())
        }
    }

    pub fn send(&self, command: &Command) -> CallResult<(u64, Receiver<(u64, Response)>)> {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let (route, receiver) = mpsc::channel();
        self.routes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(id, route);
        let envelope = Envelope::new(self.owner.clone(), id, command.clone());
        let mut stdin = self.stdin.lock().unwrap_or_else(|p| p.into_inner());
        write_frame(&mut *stdin, &envelope).map_err(|error| {
            CallError::protocol(format!(
                "cannot write to the adapter: {error}{}",
                self.stderr_tail()
            ))
        })?;
        Ok((id, receiver))
    }

    fn forget(&self, id: u64) {
        self.routes
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&id);
    }

    pub fn receive(
        &self,
        command: &Command,
        id: u64,
        receiver: &Receiver<(u64, Response)>,
    ) -> CallResult<Response> {
        let outcome = receiver.recv_timeout(CALL_TIMEOUT);
        self.forget(id);
        let (_, response) = outcome.map_err(|_| {
            CallError::protocol(format!(
                "no answer to `{:?}` within {} s{}",
                command.method(),
                CALL_TIMEOUT.as_secs(),
                self.stderr_tail()
            ))
        })?;
        response
            .validate_for(command)
            .map_err(CallError::protocol)?;
        match response {
            Response::Error { error } => Err(from_failure(error)),
            response => Ok(response),
        }
    }

    fn call(&self, command: Command) -> CallResult<Response> {
        let (id, receiver) = self.send(&command)?;
        self.receive(&command, id, &receiver)
    }

    fn ack(&self, command: Command) -> CallResult<()> {
        match self.call(command)? {
            Response::Ack => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    fn memory(&self, command: Command) -> CallResult<MemoryReport> {
        match self.call(command)? {
            Response::Memory { report } => Ok(report),
            other => Err(unexpected(&other)),
        }
    }

    /// Why the exchange was not clean, if it was not.
    pub fn clean(&self) -> Result<String, String> {
        let violations = self.violations.lock().unwrap_or_else(|p| p.into_inner());
        if violations.is_empty() {
            Ok("every message was well-formed, owned and expected".into())
        } else {
            Err(violations.join("; "))
        }
    }

    fn describe(&self) -> CallResult<Descriptor> {
        match self.call(Command::Describe)? {
            Response::Descriptor { descriptor } => Ok(descriptor),
            other => Err(unexpected(&other)),
        }
    }

    /// Ask the adapter to shut down and wait for it to exit. One in a container
    /// is not done until the container is gone.
    fn shutdown(mut self) -> Result<String, String> {
        let acknowledged = self.ack(Command::Shutdown);
        let deadline = Instant::now() + EXIT_TIMEOUT;
        let status = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20))
                }
                _ => break None,
            }
        };
        acknowledged.map_err(|error| error.to_string())?;
        match status {
            Some(status) if status.success() => match &mut self.container {
                None => Ok("acknowledged; the process exited".into()),
                Some(container) => container
                    .wait_gone()
                    .map(|()| "acknowledged; the container exited and is gone".into()),
            },
            Some(status) => Err(format!(
                "the process exited with {status}{}",
                self.stderr_tail()
            )),
            None => Err(format!(
                "the process did not exit within {} s of shutdown",
                EXIT_TIMEOUT.as_secs()
            )),
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn check_descriptor(descriptor: &Descriptor, manifest: &PackManifest) -> Result<String, String> {
    descriptor.validate()?;
    let identity = [
        ("backend", &descriptor.backend, &manifest.backend),
        ("profile", &descriptor.profile, &manifest.profile),
        (
            "pack_version",
            &descriptor.pack_version,
            &manifest.pack_version,
        ),
    ];
    for (key, described, signed) in identity {
        if described != signed {
            return Err(format!(
                "`{key}` is `{described}`, the manifest says `{signed}`"
            ));
        }
    }
    let lists = [
        ("formats", &descriptor.formats, &manifest.formats),
        (
            "model_types",
            &descriptor.model_types,
            &manifest.model_types,
        ),
        ("tasks", &descriptor.tasks, &manifest.tasks),
    ];
    for (key, described, signed) in lists {
        if normalized(described) != normalized(signed) {
            return Err(format!(
                "`{key}` is {described:?}, the manifest says {signed:?}"
            ));
        }
    }
    let (d, m) = (&descriptor.capabilities, &manifest.capabilities);
    let capabilities = [
        ("batching", d.batching, m.batching),
        ("streaming", d.streaming, m.streaming),
        ("cancellation", d.cancellation, m.cancellation),
        ("memory_reporting", d.memory_reporting, m.memory_reporting),
        (
            "concurrent_inference",
            d.concurrent_inference,
            m.concurrent_inference,
        ),
        ("kv_participation", d.kv_participation, m.kv_participation),
        ("openai_wire", d.openai_wire, m.openai_wire),
        ("elastic_memory", d.elastic_memory, m.elastic_memory),
    ];
    for (key, described, signed) in capabilities {
        if described != signed {
            return Err(format!(
                "capability `{key}` is {described}, the manifest says {signed}"
            ));
        }
    }
    Ok(format!(
        "{} {} {}",
        descriptor.backend, descriptor.profile, descriptor.pack_version
    ))
}

pub struct ManagedPack {
    program: PathBuf,
    /// Starts the program in a container, for a pack that runs in one.
    launcher: Option<Launcher>,
    manifest: PackManifest,
    devices: Vec<DeviceAssignment>,
    model_manifest: Value,
    kv_connection: Option<Value>,
    starts: AtomicU64,
}

/// Check the entrypoint and the descriptor. `None` when the pack cannot be
/// exercised further.
pub fn open(
    manifest: &PackManifest,
    root: &Path,
    case: &Case,
    report: &mut Report,
) -> Option<ManagedPack> {
    let program = match manifest.entrypoint_path(root) {
        Ok(path) if path.is_file() => path,
        Ok(path) => {
            report.fail(
                "managed.entrypoint",
                format!("{} is not a file", path.display()),
            );
            return None;
        }
        Err(error) => {
            report.fail("managed.entrypoint", error);
            return None;
        }
    };
    report.pass("managed.entrypoint", program.display().to_string());
    let launcher = match &manifest.container {
        None => None,
        Some(container) => {
            let launcher = root
                .canonicalize()
                .map_err(|error| format!("pack root {}: {error}", root.display()))
                .and_then(|root| Launcher::new(container, &root, &program, case));
            let outcome = launcher.and_then(|launcher| {
                let image = launcher.check_image()?;
                Ok((launcher, image))
            });
            match outcome {
                Ok((launcher, image)) => {
                    report.pass("container.image", image);
                    Some(launcher)
                }
                Err(error) => {
                    report.fail("container.image", error);
                    return None;
                }
            }
        }
    };
    let from_zero = launcher.as_ref().is_some_and(Launcher::renumbers_devices);
    let pack = ManagedPack {
        program,
        launcher,
        manifest: manifest.clone(),
        devices: case
            .devices
            .iter()
            .zip(0..)
            .map(|(device, position)| DeviceAssignment {
                kind: device.kind.clone(),
                device_id: if from_zero {
                    position
                } else {
                    device.device_id
                },
            })
            .collect(),
        model_manifest: case.model_manifest.clone(),
        kv_connection: case.kv_connection.clone(),
        starts: AtomicU64::new(0),
    };
    let outcome = pack.spawn().and_then(|client| {
        let descriptor = client.describe();
        let _ = client.shutdown();
        descriptor
    });
    let outcome = outcome
        .map_err(|error| error.to_string())
        .and_then(|descriptor| check_descriptor(&descriptor, manifest));
    report.record("describe", outcome).then_some(pack)
}

impl ManagedPack {
    fn spawn(&self) -> CallResult<Client> {
        let instance = self.starts.fetch_add(1, Ordering::SeqCst);
        match &self.launcher {
            None => {
                let mut start = Process::new(&self.program);
                start.arg(PROTOCOL_ARGUMENT);
                Client::spawn(start, None, instance)
            }
            Some(launcher) => {
                let (container, start) = launcher
                    .create(PROTOCOL_ARGUMENT)
                    .map_err(CallError::protocol)?;
                Client::spawn(start, Some(container), instance)
            }
        }
    }

    /// Start an instance; `elastic_memory` is the model package's switch.
    pub fn instance(
        &self,
        settings: &Map<String, Value>,
        elastic_memory: bool,
    ) -> CallResult<ManagedInstance> {
        let client = self.spawn()?;
        let descriptor = client.describe()?;
        check_descriptor(&descriptor, &self.manifest).map_err(CallError::protocol)?;
        client.ack(Command::Initialize {
            config: Initialize {
                backend: self.manifest.backend.clone(),
                profile: self.manifest.profile.clone(),
                pack_version: self.manifest.pack_version.clone(),
                devices: self.devices.clone(),
                manifest: self.model_manifest.clone(),
                options: settings.clone().into_iter().collect::<BTreeMap<_, _>>(),
                kv_connection: self.kv_connection.clone(),
                elastic_memory,
            },
        })?;
        Ok(ManagedInstance {
            client,
            grants: 0,
            declares_elastic_memory: self.manifest.capabilities.elastic_memory,
        })
    }
}

/// Stop the container while the adapter streams, the way the engine stops a
/// backend that hangs. The stop counts only once the container is gone. Not run
/// without a `stream_request`: no other request is sure to be running still.
pub fn stop_during_request(pack: &ManagedPack, case: &Case, report: &mut Report) {
    let Some(request) = case
        .stream_request
        .as_ref()
        .filter(|_| pack.manifest.capabilities.streaming)
    else {
        return;
    };
    let outcome = pack
        .instance(&case.settings, false)
        .map_err(|error| error.to_string())
        .and_then(|mut instance| stop_while_streaming(&mut instance, case, request));
    report.record("container.stop-during-request", outcome);
}

fn stop_while_streaming(
    instance: &mut ManagedInstance,
    case: &Case,
    request: &InferenceRequest,
) -> Result<String, String> {
    let planned = ok(instance.planned_memory(&case.model))?;
    ok(instance.load(&case.model, &planned))?;
    let request_id = Ids::new().next();
    let command = Command::InferStream {
        request: tensor_request(request_id, request),
        admission: instance.request_grant(request_id, request),
    };
    let (_, answers) = ok(instance.client.send(&command))?;
    let (_, first) = answers
        .recv_timeout(CALL_TIMEOUT)
        .map_err(|_| "the stream did not start".to_string())?;
    if !matches!(first, Response::StreamChunk { .. })
        || answers.try_iter().any(|(_, answer)| {
            matches!(answer, Response::StreamEnd { .. } | Response::Error { .. })
        })
    {
        return Err("the stream ended before the stop; it needs a longer `stream_request`".into());
    }
    let container = instance
        .client
        .container
        .as_mut()
        .ok_or("the adapter does not run in a container")?;
    let started = Instant::now();
    container.stop()?;
    Ok(format!(
        "the container was gone {:.1} s after the stop signal",
        started.elapsed().as_secs_f64()
    ))
}

impl Pack for ManagedPack {
    fn start(&self, settings: &Map<String, Value>) -> CallResult<Box<dyn Instance>> {
        Ok(Box::new(self.instance(settings, false)?))
    }
}

pub struct ManagedInstance {
    pub client: Client,
    grants: u64,
    declares_elastic_memory: bool,
}

fn tensor_request(request_id: u64, request: &InferenceRequest) -> Request {
    Request {
        request_id,
        input: Input::Tensors(request.clone()),
    }
}

fn tensor(output: Output) -> CallResult<BinaryTensorPacket> {
    match output {
        Output::Tensor(tensor) => Ok(tensor),
        _ => Err(CallError::protocol(
            "a tensor request was answered with a non-tensor output",
        )),
    }
}

impl ManagedInstance {
    fn admission(&mut self, request_ids: Vec<u64>, limits: MemoryReport) -> Admission {
        self.grants += 1;
        Admission {
            grant_id: format!("kit-grant-{}", self.grants),
            request_ids,
            limits,
        }
    }

    /// Admit a request with what the adapter estimates it needs.
    fn request_grant(&mut self, request_id: u64, request: &InferenceRequest) -> Admission {
        let limits = self.request_memory(request_id, request).unwrap_or_default();
        self.admission(vec![request_id], limits)
    }

    pub fn infer_command(&mut self, request_id: u64, request: &InferenceRequest) -> Command {
        let admission = self.request_grant(request_id, request);
        Command::Infer {
            request: tensor_request(request_id, request),
            admission,
        }
    }

    pub fn memory_demand(&self) -> CallResult<Vec<ElasticAllocation>> {
        match self.client.call(Command::MemoryDemand)? {
            Response::MemoryDemand { allocations } => Ok(allocations),
            other => Err(unexpected(&other)),
        }
    }

    pub fn resize_command(&mut self, limits: &MemoryReport) -> Command {
        Command::ResizeMemory {
            admission: self.admission(Vec::new(), limits.clone()),
        }
    }

    /// Replace the model's grant. The answer was checked against it.
    pub fn resize(&mut self, limits: &MemoryReport) -> CallResult<MemoryReport> {
        let command = self.resize_command(limits);
        self.client.memory(command)
    }

    pub fn result(&self, response: Response) -> CallResult<BinaryTensorPacket> {
        match response {
            Response::Result { result } => tensor(result.output),
            other => Err(unexpected(&other)),
        }
    }
}

impl Instance for ManagedInstance {
    fn planned_memory(&mut self, model: &Path) -> CallResult<MemoryReport> {
        self.client.memory(Command::PlannedMemory {
            model_path: model.to_string_lossy().into_owned(),
        })
    }

    fn load(&mut self, model: &Path, grant: &MemoryReport) -> CallResult<()> {
        let admission = self.admission(Vec::new(), grant.clone());
        self.client.ack(Command::Load {
            model_path: model.to_string_lossy().into_owned(),
            admission,
        })
    }

    fn request_memory(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<MemoryReport> {
        self.client.memory(Command::PlannedRequestMemory {
            request: tensor_request(request_id, request),
        })
    }

    fn infer(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<BinaryTensorPacket> {
        let command = self.infer_command(request_id, request);
        let response = self.client.call(command)?;
        self.result(response)
    }

    fn infer_concurrent(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> Vec<CallResult<BinaryTensorPacket>> {
        let commands: Vec<Command> = requests
            .iter()
            .map(|(id, request)| self.infer_command(*id, request))
            .collect();
        let sent: Vec<_> = commands
            .iter()
            .map(|command| self.client.send(command))
            .collect();
        commands
            .iter()
            .zip(sent)
            .map(|(command, sent)| {
                let (id, receiver) = sent?;
                let response = self.client.receive(command, id, &receiver)?;
                self.result(response)
            })
            .collect()
    }

    fn infer_batch(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> CallResult<Vec<BinaryTensorPacket>> {
        let mut limits = MemoryReport::default();
        for (id, request) in requests {
            if let Ok(mut report) = self.request_memory(*id, request) {
                // One grant for the batch: allocation ids must stay unique.
                for allocation in &mut report.allocations {
                    allocation.allocation_id = format!("{id}/{}", allocation.allocation_id);
                }
                limits.allocations.extend(report.allocations);
            }
        }
        let admission = self.admission(requests.iter().map(|(id, _)| *id).collect(), limits);
        let command = Command::InferBatch {
            requests: requests
                .iter()
                .map(|(id, request)| tensor_request(*id, request))
                .collect(),
            admission,
        };
        match self.client.call(command)? {
            // `validate_for` checked the count, order and request ids.
            Response::BatchResult { results } => results
                .into_iter()
                .map(|item| tensor(item.output))
                .collect(),
            other => Err(unexpected(&other)),
        }
    }

    fn stream(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
        cancel_after_first_chunk: bool,
    ) -> StreamRun {
        let admission = self.request_grant(request_id, request);
        let command = Command::InferStream {
            request: tensor_request(request_id, request),
            admission,
        };
        let (id, receiver) = match self.client.send(&command) {
            Ok(sent) => sent,
            Err(error) => return StreamRun::failed(error),
        };
        let mut progress = StreamProgress::default();
        let mut run = StreamRun::failed(CallError::protocol("the stream did not end"));
        let mut cancel_arrival: Option<u64> = None;
        loop {
            let Ok((arrival, response)) = receiver.recv_timeout(CALL_TIMEOUT) else {
                run.end = Err(CallError::protocol(format!(
                    "the stream stalled for {} s{}",
                    CALL_TIMEOUT.as_secs(),
                    self.client.stderr_tail()
                )));
                break;
            };
            if let Err(problem) = progress.accept(&command, &response) {
                run.violations.push(problem);
            }
            match response {
                Response::StreamChunk { .. } => {
                    run.chunks += 1;
                    if cancel_arrival.is_some_and(|cancelled| arrival > cancelled) {
                        run.chunks_after_cancel += 1;
                    }
                    if cancel_after_first_chunk && run.cancel.is_none() {
                        let cancel = Command::Cancel {
                            request_ids: vec![request_id],
                        };
                        run.cancel = Some(match self.client.send(&cancel) {
                            Err(error) => Err(error),
                            Ok((cancel_id, cancel_receiver)) => {
                                let outcome = cancel_receiver.recv_timeout(CALL_TIMEOUT);
                                self.client.forget(cancel_id);
                                match outcome {
                                    Err(_) => Err(CallError::protocol("no answer to cancel")),
                                    Ok((acknowledged, response)) => {
                                        cancel_arrival = Some(acknowledged);
                                        match response.validate_for(&cancel) {
                                            Err(problem) => Err(CallError::protocol(problem)),
                                            Ok(()) => match response {
                                                Response::Cancelled { .. } => Ok(()),
                                                Response::Error { error } => {
                                                    Err(from_failure(error))
                                                }
                                                other => Err(unexpected(&other)),
                                            },
                                        }
                                    }
                                }
                            }
                        });
                    }
                }
                Response::StreamEnd { error, .. } => {
                    run.end = error.map_or(Ok(()), |failure| Err(from_failure(failure)));
                    break;
                }
                Response::Error { error } => {
                    run.end = Err(from_failure(error));
                    break;
                }
                other => run.violations.push(unexpected(&other).message),
            }
        }
        self.client.forget(id);
        run
    }

    fn cancel(&mut self, request_ids: &[u64]) -> CallResult<()> {
        match self.client.call(Command::Cancel {
            request_ids: request_ids.to_vec(),
        })? {
            Response::Cancelled { .. } => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    fn actual_memory(&mut self) -> CallResult<MemoryReport> {
        self.client.memory(Command::ActualMemory)
    }

    fn metrics(&mut self) -> CallResult<()> {
        match self.client.call(Command::Metrics)? {
            Response::Metrics { .. } => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    fn model_info(&mut self) -> CallResult<()> {
        match self.client.call(Command::ModelInfo)? {
            Response::ModelInfo { .. } => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    fn batching_policy(&mut self) -> CallResult<()> {
        match self.client.call(Command::BatchingPolicy)? {
            Response::BatchingPolicy { .. } => Ok(()),
            other => Err(unexpected(&other)),
        }
    }

    fn kv_capabilities(&mut self) -> CallResult<KvBackendCapabilities> {
        match self.client.call(Command::KvCapabilities)? {
            Response::KvCapabilities { capabilities } => Ok(capabilities),
            other => Err(unexpected(&other)),
        }
    }

    fn kv_topology(&mut self) -> CallResult<Option<KvTopology>> {
        match self.client.call(Command::KvTopology)? {
            Response::KvTopology { topology } => Ok(Some(topology)),
            other => Err(unexpected(&other)),
        }
    }

    fn health(&mut self) -> CallResult<()> {
        match self.client.call(Command::Health)? {
            Response::Health { healthy: true, .. } => Ok(()),
            Response::Health { details, .. } => Err(CallError::new(
                Kind::Backend,
                format!("unhealthy: {details}"),
            )),
            other => Err(unexpected(&other)),
        }
    }

    fn unload(&mut self) -> CallResult<()> {
        self.client.ack(Command::Unload)
    }

    fn transport_checks(&mut self, report: &mut Report, ids: &mut Ids, case: &Case) {
        // A grant for another request id must be refused. The command is
        // invalid on purpose, so the kit does not validate the answer's kind.
        let request_id = ids.next();
        let foreign = self.admission(vec![ids.next()], MemoryReport::default());
        let command = Command::Infer {
            request: tensor_request(request_id, &case.request),
            admission: foreign,
        };
        let outcome = self.client.send(&command).and_then(|(id, receiver)| {
            let answer = receiver.recv_timeout(CALL_TIMEOUT);
            self.client.forget(id);
            match answer {
                Err(_) => Err(CallError::protocol(
                    "no answer to an infer with a foreign grant",
                )),
                Ok((_, Response::Error { error })) => Err(from_failure(error)),
                Ok((_, other)) => Ok(other),
            }
        });
        report.record(
            "admission.foreign-grant-fails",
            expect_error(outcome, "inference under another request's grant"),
        );

        // The model package did not turn elastic memory on.
        if self.declares_elastic_memory {
            report.record(
                "elastic.off",
                ok(self.memory_demand()).and_then(|rows| {
                    if rows.is_empty() {
                        Ok("no demand while elastic memory is off".into())
                    } else {
                        Err(format!("{} allocation(s) are elastic", rows.len()))
                    }
                }),
            );
        }
        report.record("protocol.clean", self.client.clean());
    }

    fn shutdown(self: Box<Self>) -> Result<String, String> {
        self.client.shutdown()
    }
}
