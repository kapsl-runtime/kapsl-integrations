//! The loop driven over in-memory pipes with a scripted backend.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufReader, Read, Write};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::Duration;

use kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, MemoryReport, OpenAiWireEndpoint, OpenAiWireFormat,
    OpenAiWireRequest,
};
use kapsl_managed_abi::{
    Admission, BatchingMode, BatchingPolicy, Capabilities, Command, Descriptor, DeviceAssignment,
    Envelope, ErrorCode, Failure, Initialize, Input, InstanceIdentity, Method, Output, Request,
    Response, MANAGED_BACKEND_PROTOCOL_VERSION,
};

use crate::state::{Lifecycle, Phase};
use crate::{failure, serve, Backend, Cancellation, ServeEnd, StreamSink};

const WAIT: Duration = Duration::from_secs(10);

#[derive(Default)]
struct Script {
    load_delay_ms: AtomicUsize,
    loads: AtomicUsize,
    unloads: AtomicUsize,
    shut_down: AtomicBool,
    running: AtomicUsize,
}

struct ScriptedBackend(Arc<Script>);

fn mode(request: &Request) -> String {
    match &request.input {
        Input::OpenaiWire(wire) => String::from_utf8_lossy(&wire.body).into_owned(),
        Input::Tensors(_) => String::new(),
    }
}

impl Backend for ScriptedBackend {
    fn descriptor(&self) -> Descriptor {
        let mut methods: BTreeSet<Method> = [
            Method::Describe,
            Method::Initialize,
            Method::PlannedMemory,
            Method::Load,
            Method::PlannedRequestMemory,
            Method::Infer,
            Method::ActualMemory,
            Method::Metrics,
            Method::ModelInfo,
            Method::BatchingPolicy,
            Method::Health,
            Method::Unload,
            Method::Shutdown,
        ]
        .into();
        methods.insert(Method::InferStream);
        methods.insert(Method::Cancel);
        Descriptor {
            schema_version: 1,
            protocol_version: MANAGED_BACKEND_PROTOCOL_VERSION,
            execution_mode: "managed".into(),
            backend: "scripted".into(),
            profile: "cpu".into(),
            pack_version: "0.1.0".into(),
            formats: vec!["test".into()],
            model_types: vec![],
            tasks: vec!["text-generation".into()],
            capabilities: Capabilities {
                streaming: true,
                cancellation: true,
                memory_reporting: true,
                concurrent_inference: true,
                ..Capabilities::default()
            },
            methods,
        }
    }

    async fn initialize(
        &self,
        _owner: InstanceIdentity,
        _config: Initialize,
    ) -> Result<(), Failure> {
        Ok(())
    }

    async fn planned_memory(&self, _model_path: String) -> Result<MemoryReport, Failure> {
        Ok(MemoryReport::default())
    }

    async fn planned_request_memory(&self, _request: Request) -> Result<MemoryReport, Failure> {
        Ok(MemoryReport::default())
    }

    async fn load(&self, model_path: String, _admission: Admission) -> Result<(), Failure> {
        let delay = self.0.load_delay_ms.load(Ordering::SeqCst) as u64;
        tokio::time::sleep(Duration::from_millis(delay)).await;
        if model_path == "missing" {
            return Err(failure(ErrorCode::InvalidArgument, "no such model"));
        }
        self.0.loads.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn infer(
        &self,
        request: Request,
        _admission: Admission,
        cancel: Cancellation,
    ) -> Result<Output, Failure> {
        let mode = mode(&request);
        if mode.contains("panic") {
            panic!("scripted panic");
        }
        if mode.contains("wait") {
            self.0.running.fetch_add(1, Ordering::SeqCst);
            cancel.cancelled().await;
            self.0.running.fetch_sub(1, Ordering::SeqCst);
            return Err(failure(ErrorCode::Cancelled, "cancelled"));
        }
        if mode.contains("slow") {
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        if let Some(rest) = mode.split("connect:").nth(1) {
            // Needs the runtime's IO driver, as every HTTP bridge does.
            let port: u16 = rest
                .trim_end_matches(|c: char| !c.is_ascii_digit())
                .parse()
                .unwrap();
            return tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .map(|_| Output::OpenaiChunk(b"connected".to_vec()))
                .map_err(|error| failure(ErrorCode::BackendError, error.to_string()));
        }
        Ok(Output::OpenaiChunk(mode.into_bytes()))
    }

    async fn infer_stream(
        &self,
        request: Request,
        _admission: Admission,
        sink: StreamSink,
        cancel: Cancellation,
    ) -> Result<(), Failure> {
        let mode = mode(&request);
        sink.send(Output::OpenaiChunk(b"a".to_vec()))?;
        if mode.contains("wait") {
            cancel.cancelled().await;
            return Err(failure(ErrorCode::Cancelled, "cancelled"));
        }
        sink.send(Output::OpenaiChunk(b"b".to_vec()))?;
        sink.send(Output::OpenaiChunk(b"c".to_vec()))?;
        Ok(())
    }

    async fn actual_memory(&self) -> Result<MemoryReport, Failure> {
        Ok(MemoryReport::default())
    }

    async fn metrics(&self) -> Result<EngineMetrics, Failure> {
        Err(failure(ErrorCode::Unsupported, "not scripted"))
    }

    async fn model_info(&self) -> Result<EngineModelInfo, Failure> {
        Err(failure(ErrorCode::Unsupported, "not scripted"))
    }

    fn batching_policy(&self) -> BatchingPolicy {
        BatchingPolicy {
            mode: BatchingMode::Delegated,
            max_requests: 4,
            queue_delay_ms: None,
            max_batched_tokens: None,
            supports_priority: false,
        }
    }

    async fn health(&self) -> (bool, String) {
        (true, "scripted".into())
    }

    async fn unload(&self) -> Result<(), Failure> {
        self.0.unloads.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    async fn shutdown(&self) {
        self.0.shut_down.store(true, Ordering::SeqCst);
    }
}

/// Bytes the test writes, read by the loop as stdin.
struct PipeIn {
    chunks: mpsc::Receiver<Vec<u8>>,
    current: Vec<u8>,
    offset: usize,
}

impl Read for PipeIn {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        while self.offset == self.current.len() {
            match self.chunks.recv() {
                Ok(chunk) => {
                    self.current = chunk;
                    self.offset = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let count = buffer.len().min(self.current.len() - self.offset);
        buffer[..count].copy_from_slice(&self.current[self.offset..self.offset + count]);
        self.offset += count;
        Ok(count)
    }
}

/// The loop's stdout, split into frames for the test.
struct PipeOut {
    pending: Vec<u8>,
    frames: mpsc::Sender<Envelope<Response>>,
}

impl Write for PipeOut {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.pending.extend_from_slice(bytes);
        while let Some(end) = self.pending.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            let frame = serde_json::from_slice(&line).expect("a response frame");
            let _ = self.frames.send(frame);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Harness {
    input: Option<mpsc::Sender<Vec<u8>>>,
    output: mpsc::Receiver<Envelope<Response>>,
    held: Vec<Envelope<Response>>,
    server: Option<JoinHandle<ServeEnd>>,
    owner: InstanceIdentity,
    next_id: u64,
    script: Arc<Script>,
}

fn owner(instance: &str) -> InstanceIdentity {
    InstanceIdentity {
        instance_id: instance.into(),
        model_id: 7,
        replica_id: 0,
    }
}

impl Harness {
    fn start() -> Self {
        let script = Arc::new(Script::default());
        let (input, chunks) = mpsc::channel();
        let (frames, output) = mpsc::channel();
        let backend = ScriptedBackend(script.clone());
        let server = std::thread::spawn(move || {
            serve(
                backend,
                BufReader::new(PipeIn {
                    chunks,
                    current: Vec::new(),
                    offset: 0,
                }),
                PipeOut {
                    pending: Vec::new(),
                    frames,
                },
            )
        });
        Self {
            input: Some(input),
            output,
            held: Vec::new(),
            server: Some(server),
            owner: owner("instance-1"),
            next_id: 1,
            script,
        }
    }

    fn write(&self, envelope: &Envelope<Command>) {
        let mut line = serde_json::to_vec(envelope).expect("encode");
        line.push(b'\n');
        self.input
            .as_ref()
            .expect("input open")
            .send(line)
            .expect("loop alive");
    }

    fn send(&mut self, command: Command) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.write(&Envelope::new(self.owner.clone(), id, command));
        id
    }

    /// The next frame answering command `id`, keeping others for later.
    fn frame(&mut self, id: u64) -> Envelope<Response> {
        if let Some(index) = self.held.iter().position(|frame| frame.id == id) {
            return self.held.remove(index);
        }
        loop {
            let frame = self.output.recv_timeout(WAIT).expect("a response in time");
            if frame.id == id {
                return frame;
            }
            self.held.push(frame);
        }
    }

    fn response(&mut self, id: u64) -> Response {
        self.frame(id).body
    }

    fn call(&mut self, command: Command) -> Response {
        let id = self.send(command);
        self.response(id)
    }

    fn close(&mut self) -> ServeEnd {
        self.input.take();
        self.server
            .take()
            .expect("running")
            .join()
            .expect("loop thread")
    }

    fn loaded() -> Self {
        let mut harness = Self::start();
        expect_ack(harness.call(initialize()));
        expect_ack(harness.call(load("model")));
        harness
    }
}

fn initialize() -> Command {
    Command::Initialize {
        config: Initialize {
            backend: "scripted".into(),
            profile: "cpu".into(),
            pack_version: "0.1.0".into(),
            devices: vec![DeviceAssignment {
                kind: "cpu".into(),
                device_id: 0,
            }],
            manifest: serde_json::json!({}),
            options: BTreeMap::new(),
            kv_connection: None,
            elastic_memory: false,
        },
    }
}

fn grant(ids: &[u64]) -> Admission {
    Admission {
        grant_id: "grant-1".into(),
        request_ids: ids.to_vec(),
        limits: MemoryReport::default(),
    }
}

fn load(path: &str) -> Command {
    Command::Load {
        model_path: path.into(),
        admission: grant(&[]),
    }
}

fn request(id: u64, mode: &str) -> Request {
    Request {
        request_id: id,
        input: Input::OpenaiWire(OpenAiWireRequest::new(
            OpenAiWireEndpoint::Completions,
            OpenAiWireFormat::Json,
            format!("{{\"mode\":\"{mode}\"}}").into_bytes(),
        )),
    }
}

fn infer(id: u64, mode: &str) -> Command {
    Command::Infer {
        request: request(id, mode),
        admission: grant(&[id]),
    }
}

fn stream(id: u64, mode: &str) -> Command {
    Command::InferStream {
        request: request(id, mode),
        admission: grant(&[id]),
    }
}

fn expect_ack(response: Response) {
    assert!(matches!(response, Response::Ack), "{response:?}");
}

fn expect_error(response: Response, code: ErrorCode) -> String {
    match response {
        Response::Error { error } if error.code == code => error.message,
        other => panic!("expected {code:?}, got {other:?}"),
    }
}

fn wait_until(what: &str, check: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + WAIT;
    while !check() {
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn describe_works_before_initialize_and_other_methods_do_not() {
    let mut harness = Harness::start();
    match harness.call(Command::Describe) {
        Response::Descriptor { descriptor } => assert_eq!(descriptor.backend, "scripted"),
        other => panic!("{other:?}"),
    }
    expect_error(harness.call(Command::Health), ErrorCode::NotReady);
    expect_error(harness.call(load("model")), ErrorCode::NotReady);
    expect_error(harness.call(infer(1, "echo")), ErrorCode::NotReady);
    expect_ack(harness.call(initialize()));
    expect_error(harness.call(initialize()), ErrorCode::InvalidArgument);
    assert!(matches!(
        harness.call(Command::Health),
        Response::Health { healthy: true, .. }
    ));
    assert_eq!(harness.close(), ServeEnd::HostClosed);
    assert!(harness.script.shut_down.load(Ordering::SeqCst));
}

#[test]
fn lifecycle_order_is_enforced() {
    let mut harness = Harness::start();
    expect_ack(harness.call(initialize()));
    expect_error(harness.call(infer(1, "echo")), ErrorCode::NotReady);
    expect_error(harness.call(Command::Unload), ErrorCode::InvalidArgument);
    expect_error(harness.call(load("missing")), ErrorCode::InvalidArgument);
    expect_ack(harness.call(load("model")));
    expect_error(harness.call(load("model")), ErrorCode::InvalidArgument);
    assert!(matches!(
        harness.call(infer(2, "echo")),
        Response::Result { result } if result.request_id == 2
    ));
    expect_ack(harness.call(Command::Unload));
    expect_error(harness.call(infer(3, "echo")), ErrorCode::NotReady);
    expect_ack(harness.call(load("model")));
    assert_eq!(harness.script.loads.load(Ordering::SeqCst), 2);
    assert_eq!(harness.script.unloads.load(Ordering::SeqCst), 1);
    let id = harness.send(Command::Shutdown);
    expect_ack(harness.response(id));
    assert_eq!(harness.close(), ServeEnd::Shutdown);
}

#[test]
fn inference_during_load_is_not_ready_and_health_still_answers() {
    let mut harness = Harness::start();
    expect_ack(harness.call(initialize()));
    harness.script.load_delay_ms.store(300, Ordering::SeqCst);
    let loading = harness.send(load("model"));
    expect_error(harness.call(infer(1, "echo")), ErrorCode::NotReady);
    assert!(matches!(
        harness.call(Command::Health),
        Response::Health { .. }
    ));
    expect_error(harness.call(Command::Unload), ErrorCode::NotReady);
    expect_ack(harness.response(loading));
    harness.close();
}

#[test]
fn another_owner_and_reused_ids_are_refused() {
    let mut harness = Harness::loaded();
    let stranger = Envelope::new(owner("instance-2"), 99, Command::Health);
    harness.write(&stranger);
    let frame = harness.frame(99);
    assert_eq!(frame.owner, owner("instance-2"));
    expect_error(frame.body, ErrorCode::InvalidArgument);

    let reused = Envelope::new(harness.owner.clone(), 1, Command::Health);
    harness.write(&reused);
    let message = expect_error(harness.response(1), ErrorCode::InvalidArgument);
    assert!(message.contains("command id 1"), "{message}");

    assert!(matches!(
        harness.call(infer(5, "echo")),
        Response::Result { .. }
    ));
    let message = expect_error(harness.call(infer(5, "echo")), ErrorCode::InvalidArgument);
    assert!(message.contains("request id 5"), "{message}");
    harness.close();
}

#[test]
fn a_foreign_grant_is_refused() {
    let mut harness = Harness::loaded();
    let response = harness.call(Command::Infer {
        request: request(4, "echo"),
        admission: grant(&[5]),
    });
    expect_error(response, ErrorCode::InvalidArgument);
    harness.close();
}

#[test]
fn cancel_waits_for_the_terminal_response() {
    let mut harness = Harness::loaded();
    let running = harness.send(infer(10, "wait"));
    let script = harness.script.clone();
    wait_until("the request runs", || {
        script.running.load(Ordering::SeqCst) == 1
    });
    let cancel = harness.send(Command::Cancel {
        request_ids: vec![10],
    });
    // The request's own terminal response arrives before the cancel answer.
    let first = harness.output.recv_timeout(WAIT).expect("a frame");
    assert_eq!(first.id, running, "{first:?}");
    expect_error(first.body, ErrorCode::Cancelled);
    assert!(matches!(
        harness.response(cancel),
        Response::Cancelled { request_ids } if request_ids == vec![10]
    ));
    // A finished request cancels fine; an unknown one does not.
    assert!(matches!(
        harness.call(Command::Cancel {
            request_ids: vec![10]
        }),
        Response::Cancelled { .. }
    ));
    expect_error(
        harness.call(Command::Cancel {
            request_ids: vec![11],
        }),
        ErrorCode::InvalidArgument,
    );
    harness.close();
}

#[test]
fn streams_are_numbered_and_end_once() {
    let mut harness = Harness::loaded();
    let id = harness.send(stream(20, "full"));
    let mut sequences = Vec::new();
    loop {
        match harness.response(id) {
            Response::StreamChunk {
                request_id,
                sequence,
                ..
            } => {
                assert_eq!(request_id, 20);
                sequences.push(sequence);
            }
            Response::StreamEnd {
                request_id,
                next_sequence,
                error,
            } => {
                assert_eq!(request_id, 20);
                assert_eq!(next_sequence, 3);
                assert!(error.is_none(), "{error:?}");
                break;
            }
            other => panic!("{other:?}"),
        }
    }
    assert_eq!(sequences, vec![0, 1, 2]);
    harness.close();
}

#[test]
fn a_cancelled_stream_ends_with_its_error() {
    let mut harness = Harness::loaded();
    let id = harness.send(stream(30, "wait"));
    assert!(matches!(
        harness.response(id),
        Response::StreamChunk { sequence: 0, .. }
    ));
    let cancel = harness.send(Command::Cancel {
        request_ids: vec![30],
    });
    match harness.response(id) {
        Response::StreamEnd {
            next_sequence,
            error: Some(error),
            ..
        } => {
            assert_eq!(next_sequence, 1);
            assert_eq!(error.code, ErrorCode::Cancelled);
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(
        harness.response(cancel),
        Response::Cancelled { .. }
    ));
    harness.close();
}

#[test]
fn unload_waits_for_running_inference() {
    let mut harness = Harness::loaded();
    let running = harness.send(infer(40, "slow"));
    let unload = harness.send(Command::Unload);
    // New work is refused while unloading.
    expect_error(harness.call(infer(41, "echo")), ErrorCode::NotReady);
    let first = harness.output.recv_timeout(WAIT).expect("a frame");
    assert_eq!(
        first.id, running,
        "inference finishes before unload answers"
    );
    expect_ack(harness.response(unload));
    harness.close();
}

#[test]
fn unload_cancels_requests_that_outlast_its_wait() {
    let mut harness = Harness::loaded();
    let stuck = harness.send(infer(42, "wait"));
    let script = harness.script.clone();
    wait_until("the request runs", || {
        script.running.load(Ordering::SeqCst) == 1
    });
    let started = std::time::Instant::now();
    let unload = harness.send(Command::Unload);
    expect_error(harness.response(stuck), ErrorCode::Cancelled);
    expect_ack(harness.response(unload));
    assert!(
        started.elapsed() >= crate::server::UNLOAD_DRAIN,
        "the request had its wait first"
    );
    assert_eq!(harness.script.unloads.load(Ordering::SeqCst), 1);
    harness.close();
}

#[test]
fn a_panicking_backend_call_becomes_a_backend_error() {
    let mut harness = Harness::loaded();
    expect_error(harness.call(infer(50, "panic")), ErrorCode::BackendError);
    // The loop survives and the request is finished.
    assert!(matches!(
        harness.call(infer(51, "echo")),
        Response::Result { .. }
    ));
    expect_ack(harness.call(Command::Unload));
    harness.close();
}

#[test]
fn backends_can_use_network_io() {
    let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut harness = Harness::loaded();
    match harness.call(infer(55, &format!("connect:{port}"))) {
        Response::Result { result } => {
            assert!(
                matches!(result.output, Output::OpenaiChunk(ref bytes) if bytes == b"connected")
            )
        }
        other => panic!("expected a result, got {other:?}"),
    }
    expect_ack(harness.call(Command::Unload));
    harness.close();
}

#[test]
fn undeclared_methods_are_unsupported() {
    let mut harness = Harness::loaded();
    expect_error(harness.call(Command::KvTopology), ErrorCode::Unsupported);
    harness.close();
}

#[test]
fn shutdown_cancels_running_requests_first() {
    let mut harness = Harness::loaded();
    let running = harness.send(infer(60, "wait"));
    let script = harness.script.clone();
    wait_until("the request runs", || {
        script.running.load(Ordering::SeqCst) == 1
    });
    let shutdown = harness.send(Command::Shutdown);
    expect_error(harness.response(running), ErrorCode::Cancelled);
    expect_ack(harness.response(shutdown));
    assert_eq!(harness.close(), ServeEnd::Shutdown);
    assert!(harness.script.shut_down.load(Ordering::SeqCst));
}

#[test]
fn a_broken_frame_ends_the_loop() {
    let mut harness = Harness::start();
    harness
        .input
        .as_ref()
        .expect("open")
        .send(b"not json\n".to_vec())
        .expect("alive");
    let end = harness.close();
    assert!(matches!(end, ServeEnd::ProtocolError(_)), "{end:?}");
}

#[test]
fn lifecycle_failures_return_to_the_previous_phase() {
    let mut lifecycle = Lifecycle::new();
    lifecycle.begin(Method::Initialize).expect("initialize");
    lifecycle.finish(Method::Initialize, false);
    assert_eq!(lifecycle.phase(), Phase::Created);
    lifecycle
        .begin(Method::Initialize)
        .expect("initialize again");
    lifecycle.finish(Method::Initialize, true);
    lifecycle.begin(Method::Load).expect("load");
    lifecycle.finish(Method::Load, true);
    lifecycle.begin(Method::Unload).expect("unload");
    lifecycle.finish(Method::Unload, false);
    assert_eq!(
        lifecycle.phase(),
        Phase::Loaded,
        "a failed unload keeps the model"
    );
}
