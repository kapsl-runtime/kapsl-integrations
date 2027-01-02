//! The command loop: reading frames, checking them, dispatching them to the
//! backend on tasks and writing the responses.

use std::future::Future;
use std::io::{self, BufRead, BufReader, Write};
use std::process::ExitCode;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

use kapsl_managed_abi::{
    read_frame, write_frame, Command, Envelope, ErrorCode, Failure, InstanceIdentity, Method,
    Output, Response, ResultItem, MANAGED_BACKEND_PROTOCOL_VERSION,
};
use tokio::sync::{mpsc, watch, Notify};

use crate::state::{IdWindow, Lifecycle, Requests, ID_WINDOW};
use crate::{failure, Backend, Cancellation};

/// The argument the engine starts a managed adapter with.
pub const PROTOCOL_ARGUMENT: &str = "--kapsl-managed-protocol=1";

/// What a pack's launcher may put before it, followed by a profile: the
/// profile of the pack that starts the adapter, when that is another pack
/// than the one the adapter was built for. A pack that runs a pack in its
/// container image starts that pack's adapter, and the engine knows the
/// adapter by the profile of the pack it started.
pub const PACK_PROFILE_ARGUMENT: &str = "--kapsl-pack-profile=";

/// How long shutdown waits for cancelled requests to send their terminal
/// responses after the backend shut down.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(5);

/// How long unload waits for running requests to end before it cancels
/// them. With [`SHUTDOWN_DRAIN`] for the cancelled ones to answer, unload
/// answers well within the minute the engine gives it, so a stuck request
/// no longer holds the engine's stop (and a wake of the same model) for the
/// whole minute (kapsl-engine#573).
#[cfg(not(test))]
pub(crate) const UNLOAD_DRAIN: Duration = Duration::from_secs(30);
#[cfg(test)]
pub(crate) const UNLOAD_DRAIN: Duration = Duration::from_secs(2);

/// Why [`serve`] returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ServeEnd {
    /// The engine sent `shutdown`.
    Shutdown,
    /// The engine closed stdin.
    HostClosed,
    /// A frame could not be read, or the adapter is broken.
    ProtocolError(String),
}

impl ServeEnd {
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Shutdown | Self::HostClosed => ExitCode::SUCCESS,
            Self::ProtocolError(_) => ExitCode::from(4),
        }
    }
}

/// The profile a launcher named on a command line that starts the protocol,
/// if it named one. `Err` for a command line that does not start it.
fn named_profile(arguments: &[String]) -> Result<Option<&str>, ()> {
    match arguments {
        [protocol] if protocol == PROTOCOL_ARGUMENT => Ok(None),
        [profile, protocol] if protocol == PROTOCOL_ARGUMENT => profile
            .strip_prefix(PACK_PROFILE_ARGUMENT)
            .filter(|profile| is_profile(profile))
            .map(Some)
            .ok_or(()),
        _ => Err(()),
    }
}

/// What the pack manifest's schema takes as a profile: 1 to 128 letters,
/// digits and `.`, `_`, `/`, `+`, `-`, starting with a letter or digit.
fn is_profile(profile: &str) -> bool {
    (1..=128).contains(&profile.len())
        && profile.as_bytes()[0].is_ascii_alphanumeric()
        && profile
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"._/+-".contains(&byte))
}

/// The profile of the pack that started this process: the one its launcher
/// named with [`PACK_PROFILE_ARGUMENT`], and `own`, the profile the adapter
/// was built for, when it named none. The adapter describes itself with it
/// and expects it at initialize.
pub fn pack_profile(own: &str) -> String {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match named_profile(&arguments) {
        Ok(Some(profile)) => profile.to_string(),
        // [`run`] refuses a command line that does not start the protocol.
        Ok(None) | Err(()) => own.to_string(),
    }
}

/// Checks the command line, then serves the protocol on stdin and stdout.
/// Logs belong on stderr.
pub fn run<B: Backend>(backend: B) -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if named_profile(&arguments).is_err() {
        let program = std::env::args().next().unwrap_or_else(|| "adapter".into());
        eprintln!("usage: {program} {PROTOCOL_ARGUMENT}");
        return ExitCode::from(2);
    }
    let end = serve(backend, BufReader::new(io::stdin()), io::stdout());
    if let ServeEnd::ProtocolError(message) = &end {
        eprintln!("managed adapter stopped: {message}");
    }
    end.exit_code()
}

/// Serves the protocol on `reader` and `writer` until shutdown, the end of
/// input or a protocol error. Blocks the calling thread.
pub fn serve<B, R, W>(backend: B, reader: R, writer: W) -> ServeEnd
where
    B: Backend,
    R: BufRead + Send + 'static,
    W: Write + Send + 'static,
{
    let descriptor = backend.descriptor();
    if let Err(error) = descriptor.validate() {
        return ServeEnd::ProtocolError(format!("the adapter's descriptor is invalid: {error}"));
    }
    // Timers and IO: backends reach their servers over loopback HTTP.
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .thread_name("managed-adapter")
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => return ServeEnd::ProtocolError(format!("start the runtime: {error}")),
    };
    let (frames, mut incoming) = mpsc::unbounded_channel();
    std::thread::Builder::new()
        .name("managed-adapter-reader".into())
        .spawn(move || read_frames(reader, frames))
        .expect("spawn the command reader");
    let shared = Arc::new(Shared {
        backend: Arc::new(backend),
        out: Arc::new(Out::new(Box::new(writer))),
        descriptor,
        lifecycle: Mutex::new(Lifecycle::new()),
        requests: Mutex::new(Requests::new()),
        drained: Notify::new(),
    });
    let end = runtime.block_on(async move {
        let mut owner: Option<InstanceIdentity> = None;
        let mut command_ids = IdWindow::new(ID_WINDOW);
        loop {
            let message = match incoming.recv().await {
                Some(Ok(Some(message))) => message,
                Some(Ok(None)) | None => {
                    stop(&shared).await;
                    return ServeEnd::HostClosed;
                }
                Some(Err(error)) => {
                    stop(&shared).await;
                    return ServeEnd::ProtocolError(error.to_string());
                }
            };
            let Envelope {
                protocol_version,
                owner: sender,
                id,
                body,
            } = message;
            if protocol_version != MANAGED_BACKEND_PROTOCOL_VERSION {
                shared.out.send_to(
                    &sender,
                    id,
                    error(failure(
                        ErrorCode::IncompatibleProtocol,
                        format!(
                            "this adapter speaks protocol {MANAGED_BACKEND_PROTOCOL_VERSION}, not {protocol_version}"
                        ),
                    )),
                );
                continue;
            }
            match &owner {
                None => {
                    if let Err(message) = sender.validate() {
                        shared.out.send_to(&sender, id, invalid(message));
                        continue;
                    }
                    owner = Some(sender.clone());
                    shared.out.bind(sender.clone());
                }
                Some(bound) if *bound == sender => {}
                Some(_) => {
                    shared.out.send_to(
                        &sender,
                        id,
                        invalid("this process belongs to another model, replica or instance"),
                    );
                    continue;
                }
            }
            if !command_ids.insert(id) {
                shared
                    .out
                    .send(id, invalid(format!("command id {id} was already used")));
                continue;
            }
            if let Err(message) = body.validate() {
                shared.out.send(id, invalid(message));
                continue;
            }
            if matches!(body, Command::Shutdown) {
                stop(&shared).await;
                shared.out.send(id, Response::Ack);
                return ServeEnd::Shutdown;
            }
            dispatch(&shared, &sender, id, body);
        }
    });
    runtime.shutdown_timeout(Duration::from_secs(1));
    end
}

fn read_frames<R: BufRead>(
    mut reader: R,
    frames: mpsc::UnboundedSender<io::Result<Option<Envelope<Command>>>>,
) {
    loop {
        let frame = read_frame::<Command>(&mut reader);
        let last = !matches!(frame, Ok(Some(_)));
        if frames.send(frame).is_err() || last {
            return;
        }
    }
}

fn error(failure: Failure) -> Response {
    Response::Error { error: failure }
}

fn invalid(message: impl Into<String>) -> Response {
    error(failure(ErrorCode::InvalidArgument, message))
}

/// Writes whole frames. The owner is bound by the first valid command.
struct Out {
    writer: Mutex<Box<dyn Write + Send>>,
    owner: OnceLock<InstanceIdentity>,
}

impl Out {
    fn new(writer: Box<dyn Write + Send>) -> Self {
        Self {
            writer: Mutex::new(writer),
            owner: OnceLock::new(),
        }
    }

    fn bind(&self, owner: InstanceIdentity) {
        let _ = self.owner.set(owner);
    }

    fn send(&self, id: u64, response: Response) {
        match self.owner.get() {
            Some(owner) => self.send_to(owner, id, response),
            None => eprintln!("managed adapter: dropped response {id}: no owner is bound"),
        }
    }

    fn send_to(&self, owner: &InstanceIdentity, id: u64, response: Response) {
        let envelope = Envelope::new(owner.clone(), id, response);
        let mut writer = lock(&self.writer);
        if let Err(error) = write_frame(&mut *writer, &envelope).and_then(|()| writer.flush()) {
            // The engine reads stdout until it stops the process; a failed
            // write means it is gone, and closing stdin will follow.
            eprintln!("managed adapter: cannot write response {id}: {error}");
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

struct Shared<B> {
    backend: Arc<B>,
    out: Arc<Out>,
    descriptor: kapsl_managed_abi::Descriptor,
    lifecycle: Mutex<Lifecycle>,
    requests: Mutex<Requests>,
    /// Notified whenever the last running request finished.
    drained: Notify,
}

impl<B> Shared<B> {
    async fn wait_drained(&self) {
        loop {
            let mut notified = std::pin::pin!(self.drained.notified());
            notified.as_mut().enable();
            if lock(&self.requests).is_idle() {
                return;
            }
            notified.await;
        }
    }

    /// Wait for the running requests before an unload, for at most
    /// [`UNLOAD_DRAIN`]; then cancel those left and give them
    /// [`SHUTDOWN_DRAIN`] to send their terminal responses.
    async fn drain_for_unload(&self) {
        let running = lock(&self.requests).running();
        if running == 0 {
            return;
        }
        eprintln!(
            "managed adapter: unload waits for {running} running request(s), at most {}s",
            UNLOAD_DRAIN.as_secs()
        );
        if tokio::time::timeout(UNLOAD_DRAIN, self.wait_drained())
            .await
            .is_ok()
        {
            return;
        }
        let left = {
            let mut requests = lock(&self.requests);
            requests.cancel_all();
            requests.running()
        };
        eprintln!(
            "managed adapter: {left} request(s) still ran after {}s; cancelled them to unload",
            UNLOAD_DRAIN.as_secs()
        );
        if tokio::time::timeout(SHUTDOWN_DRAIN, self.wait_drained())
            .await
            .is_err()
        {
            eprintln!(
                "managed adapter: {} cancelled request(s) did not end within {}s; unloading anyway",
                lock(&self.requests).running(),
                SHUTDOWN_DRAIN.as_secs()
            );
        }
    }
}

/// Runs one backend call on its own task, so a panic becomes a
/// `backend_error` instead of a lost response.
async fn guarded<T: Send + 'static>(
    call: impl Future<Output = Result<T, Failure>> + Send + 'static,
) -> Result<T, Failure> {
    match tokio::spawn(call).await {
        Ok(result) => result,
        Err(join) if join.is_panic() => Err(failure(
            ErrorCode::BackendError,
            "the backend panicked; see the adapter's log",
        )),
        Err(_) => Err(failure(
            ErrorCode::Cancelled,
            "the backend call was stopped",
        )),
    }
}

/// Cancels running requests, shuts the backend down and gives the cancelled
/// requests a bounded time to send their terminal responses.
async fn stop<B: Backend>(shared: &Arc<Shared<B>>) {
    lock(&shared.lifecycle).shut_down();
    lock(&shared.requests).cancel_all();
    let backend = shared.backend.clone();
    let _ = guarded(async move {
        backend.shutdown().await;
        Ok(())
    })
    .await;
    let _ = tokio::time::timeout(SHUTDOWN_DRAIN, shared.wait_drained()).await;
}

fn dispatch<B: Backend>(
    shared: &Arc<Shared<B>>,
    owner: &InstanceIdentity,
    id: u64,
    command: Command,
) {
    let method = command.method();
    if !shared.descriptor.methods.contains(&method) {
        shared.out.send(
            id,
            error(failure(
                ErrorCode::Unsupported,
                format!("this backend does not declare {method:?}"),
            )),
        );
        return;
    }
    if let Err(failure) = lock(&shared.lifecycle).begin(method) {
        shared.out.send(id, error(failure));
        return;
    }
    let backend = shared.backend.clone();
    match command {
        Command::Describe => shared.out.send(
            id,
            Response::Descriptor {
                descriptor: shared.descriptor.clone(),
            },
        ),
        Command::BatchingPolicy => shared.out.send(
            id,
            Response::BatchingPolicy {
                policy: backend.batching_policy(),
            },
        ),
        Command::Initialize { config } => {
            let owner = owner.clone();
            lifecycle(shared, id, method, async move {
                backend
                    .initialize(owner, config)
                    .await
                    .map(|()| Response::Ack)
            })
        }
        Command::Load {
            model_path,
            admission,
        } => lifecycle(shared, id, method, async move {
            backend
                .load(model_path, admission)
                .await
                .map(|()| Response::Ack)
        }),
        Command::Unload => {
            let waiting = shared.clone();
            lifecycle(shared, id, method, async move {
                waiting.drain_for_unload().await;
                backend.unload().await.map(|()| Response::Ack)
            })
        }
        Command::PlannedMemory { model_path } => report(shared, id, async move {
            backend
                .planned_memory(model_path)
                .await
                .map(|report| Response::Memory { report })
        }),
        Command::PlannedRequestMemory { request } => report(shared, id, async move {
            backend
                .planned_request_memory(request)
                .await
                .map(|report| Response::Memory { report })
        }),
        Command::ActualMemory => report(shared, id, async move {
            backend
                .actual_memory()
                .await
                .map(|report| Response::Memory { report })
        }),
        Command::Metrics => report(shared, id, async move {
            backend
                .metrics()
                .await
                .map(|metrics| Response::Metrics { metrics })
        }),
        Command::ModelInfo => report(shared, id, async move {
            backend
                .model_info()
                .await
                .map(|model_info| Response::ModelInfo { model_info })
        }),
        Command::KvCapabilities => report(shared, id, async move {
            backend
                .kv_capabilities()
                .await
                .map(|capabilities| Response::KvCapabilities { capabilities })
        }),
        Command::KvTopology => report(shared, id, async move {
            backend
                .kv_topology()
                .await
                .map(|topology| Response::KvTopology { topology })
        }),
        Command::Health => report(shared, id, async move {
            let (healthy, details) = backend.health().await;
            Ok(Response::Health { healthy, details })
        }),
        Command::Cancel { request_ids } => cancel(shared, id, request_ids),
        Command::Infer { request, admission } => {
            let ids = [request.request_id];
            let Some((mut cancels, done)) = start(shared, id, &ids) else {
                return;
            };
            let cancel = cancels.remove(0);
            finish_requests(shared, id, ids.to_vec(), done, async move {
                let request_id = request.request_id;
                backend
                    .infer(request, admission, cancel)
                    .await
                    .map(|output| Response::Result {
                        result: ResultItem { request_id, output },
                    })
            })
        }
        Command::InferBatch {
            requests,
            admission,
        } => {
            let ids: Vec<u64> = requests.iter().map(|request| request.request_id).collect();
            let Some((cancels, done)) = start(shared, id, &ids) else {
                return;
            };
            let expected = ids.clone();
            finish_requests(shared, id, ids, done, async move {
                let results = backend.infer_batch(requests, admission, cancels).await?;
                let returned: Vec<u64> = results.iter().map(|result| result.request_id).collect();
                if returned != expected {
                    return Err(failure(
                        ErrorCode::BackendError,
                        "the backend returned batch results that do not match the requests",
                    ));
                }
                Ok(Response::BatchResult { results })
            })
        }
        Command::InferStream { request, admission } => {
            let request_id = request.request_id;
            let Some((mut cancels, done)) = start(shared, id, &[request_id]) else {
                return;
            };
            let cancel = cancels.remove(0);
            stream(
                shared,
                id,
                request_id,
                done,
                cancel,
                move |sink, cancel| async move {
                    backend.infer_stream(request, admission, sink, cancel).await
                },
            )
        }
        // No backend on this crate has elastic memory, so `Backend` has no
        // methods for it.
        Command::MemoryDemand | Command::ResizeMemory { .. } => shared.out.send(
            id,
            error(failure(
                ErrorCode::Unsupported,
                "elastic memory is not implemented",
            )),
        ),
        Command::Shutdown => unreachable!("shutdown is handled by the loop"),
    }
}

/// `initialize`, `load` or `unload`: ends the phase `begin` entered.
fn lifecycle<B: Backend>(
    shared: &Arc<Shared<B>>,
    id: u64,
    method: Method,
    call: impl Future<Output = Result<Response, Failure>> + Send + 'static,
) {
    let shared = shared.clone();
    tokio::spawn(async move {
        let outcome = guarded(call).await;
        lock(&shared.lifecycle).finish(method, outcome.is_ok());
        shared.out.send(id, outcome.unwrap_or_else(error));
    });
}

fn report<B: Backend>(
    shared: &Arc<Shared<B>>,
    id: u64,
    call: impl Future<Output = Result<Response, Failure>> + Send + 'static,
) {
    let out = shared.out.clone();
    tokio::spawn(async move {
        out.send(id, guarded(call).await.unwrap_or_else(error));
    });
}

fn start<B: Backend>(
    shared: &Arc<Shared<B>>,
    id: u64,
    ids: &[u64],
) -> Option<(Vec<Cancellation>, watch::Sender<bool>)> {
    match lock(&shared.requests).start(ids) {
        Ok(started) => Some(started),
        Err(failure) => {
            shared.out.send(id, error(failure));
            None
        }
    }
}

/// Marks the requests finished after their terminal response was written,
/// then wakes `cancel` and `unload`.
fn release<B>(shared: &Shared<B>, ids: &[u64], done: watch::Sender<bool>) {
    let idle = {
        let mut requests = lock(&shared.requests);
        requests.finish(ids);
        requests.is_idle()
    };
    let _ = done.send(true);
    if idle {
        shared.drained.notify_waiters();
    }
}

fn finish_requests<B: Backend>(
    shared: &Arc<Shared<B>>,
    id: u64,
    ids: Vec<u64>,
    done: watch::Sender<bool>,
    call: impl Future<Output = Result<Response, Failure>> + Send + 'static,
) {
    let shared = shared.clone();
    tokio::spawn(async move {
        let response = guarded(call).await.unwrap_or_else(error);
        shared.out.send(id, response);
        release(&shared, &ids, done);
    });
}

fn stream<B, F, Fut>(
    shared: &Arc<Shared<B>>,
    id: u64,
    request_id: u64,
    done: watch::Sender<bool>,
    cancel: Cancellation,
    call: F,
) where
    B: Backend,
    F: FnOnce(StreamSink, Cancellation) -> Fut + Send + 'static,
    Fut: Future<Output = Result<(), Failure>> + Send + 'static,
{
    let shared = shared.clone();
    tokio::spawn(async move {
        let sink = StreamSink {
            out: shared.out.clone(),
            command_id: id,
            request_id,
            state: Arc::new(Mutex::new(SinkState::default())),
        };
        let state = sink.state.clone();
        let outcome = guarded(call(sink, cancel)).await;
        {
            // Closing and the end event happen under the sink's lock, so no
            // chunk can follow the end.
            let mut state = lock(&state);
            state.closed = true;
            shared.out.send(
                id,
                Response::StreamEnd {
                    request_id,
                    next_sequence: state.next,
                    error: outcome.err(),
                },
            );
        }
        release(&shared, &[request_id], done);
    });
}

fn cancel<B: Backend>(shared: &Arc<Shared<B>>, id: u64, request_ids: Vec<u64>) {
    let waiting = match lock(&shared.requests).cancel(&request_ids) {
        Ok(waiting) => waiting,
        Err(failure) => {
            shared.out.send(id, error(failure));
            return;
        }
    };
    let out = shared.out.clone();
    tokio::spawn(async move {
        for mut done in waiting {
            // A dropped sender means the request's task is gone, which is
            // quiet too.
            let _ = done.wait_for(|finished| *finished).await;
        }
        out.send(id, Response::Cancelled { request_ids });
    });
}

#[derive(Default)]
struct SinkState {
    next: u64,
    closed: bool,
}

/// Where a streamed request's chunks go. The loop numbers them from zero and
/// sends the end event once the backend's `infer_stream` returns. Clones
/// share the numbering.
#[derive(Clone)]
pub struct StreamSink {
    out: Arc<Out>,
    command_id: u64,
    request_id: u64,
    state: Arc<Mutex<SinkState>>,
}

impl StreamSink {
    pub fn request_id(&self) -> u64 {
        self.request_id
    }

    /// Sends the next chunk. Fails once the stream has ended.
    pub fn send(&self, output: Output) -> Result<(), Failure> {
        let mut state = lock(&self.state);
        if state.closed {
            return Err(failure(
                ErrorCode::BackendError,
                format!("stream {} has already ended", self.request_id),
            ));
        }
        self.out.send(
            self.command_id,
            Response::StreamChunk {
                request_id: self.request_id,
                sequence: state.next,
                output,
            },
        );
        state.next += 1;
        Ok(())
    }

    /// How many chunks were sent.
    pub fn sent(&self) -> u64 {
        lock(&self.state).next
    }
}

#[cfg(test)]
mod command_line {
    use super::*;

    fn arguments(list: &[&str]) -> Vec<String> {
        list.iter().map(|argument| argument.to_string()).collect()
    }

    #[test]
    fn the_engine_starts_the_protocol_with_one_argument() {
        assert_eq!(named_profile(&arguments(&[PROTOCOL_ARGUMENT])), Ok(None));
    }

    #[test]
    fn a_launcher_may_name_the_pack_that_starts_the_adapter() {
        assert_eq!(
            named_profile(&arguments(&[
                "--kapsl-pack-profile=cu130-flash-attn-container",
                PROTOCOL_ARGUMENT
            ])),
            Ok(Some("cu130-flash-attn-container"))
        );
    }

    #[test]
    fn any_other_command_line_does_not_start_the_protocol() {
        let long = format!("--kapsl-pack-profile={}", "a".repeat(129));
        let refused: [&[&str]; 10] = [
            &[],
            &["--kapsl-managed-protocol=2"],
            &[PROTOCOL_ARGUMENT, "extra"],
            // The profile comes first, as a launcher puts it there.
            &[PROTOCOL_ARGUMENT, "--kapsl-pack-profile=cpu-container"],
            &["--kapsl-pack-profile=cpu-container"],
            &["--kapsl-pack-profile=", PROTOCOL_ARGUMENT],
            &["--kapsl-pack-profile=-container", PROTOCOL_ARGUMENT],
            &["--kapsl-pack-profile=cpu container", PROTOCOL_ARGUMENT],
            &["--profile=cpu-container", PROTOCOL_ARGUMENT],
            &[long.as_str(), PROTOCOL_ARGUMENT],
        ];
        for refused in refused {
            assert_eq!(named_profile(&arguments(refused)), Err(()), "{refused:?}");
        }
    }
}

#[cfg(test)]
pub(crate) mod capture {
    //! A stream sink whose frames land in a buffer, for tests of code that
    //! streams.

    use super::*;

    #[derive(Clone, Default)]
    pub(crate) struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl Write for Buffer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            lock(&self.0).extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Buffer {
        pub(crate) fn responses(&self) -> Vec<Response> {
            lock(&self.0)
                .split(|&byte| byte == b'\n')
                .filter(|line| !line.is_empty())
                .map(|line| {
                    serde_json::from_slice::<Envelope<Response>>(line)
                        .expect("a response frame")
                        .body
                })
                .collect()
        }
    }

    pub(crate) fn sink(request_id: u64) -> (StreamSink, Buffer) {
        let buffer = Buffer::default();
        let out = Out::new(Box::new(buffer.clone()));
        out.bind(InstanceIdentity {
            instance_id: "test".into(),
            model_id: 1,
            replica_id: 0,
        });
        let sink = StreamSink {
            out: Arc::new(out),
            command_id: 1,
            request_id,
            state: Arc::new(Mutex::new(SinkState::default())),
        };
        (sink, buffer)
    }
}
