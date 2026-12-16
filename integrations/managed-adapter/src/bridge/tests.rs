use super::sse::decode_sse_body;
use super::{BridgeError, HttpBridge, RequestTimeouts};
use crate::Cancellation;
use hyper::body::Bytes;
use hyper::header::CONTENT_TYPE;
use hyper::{Body, Method, Request, StatusCode};
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

use futures::StreamExt;
use hyper::service::{make_service_fn, service_fn};
use hyper::{Response, Server};
use std::convert::Infallible;
use std::net::TcpListener;
use std::sync::atomic::{AtomicUsize, Ordering};
use tokio::sync::oneshot;

struct TestServer {
    endpoint: String,
    shutdown: Option<oneshot::Sender<()>>,
}

impl Drop for TestServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
    }
}

async fn start_server<F, Fut>(connections: Arc<AtomicUsize>, handler: F) -> TestServer
where
    F: Fn(Request<Body>) -> Fut + Clone + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<Response<Body>, Infallible>> + Send + 'static,
{
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let make_service = make_service_fn(move |_| {
        connections.fetch_add(1, Ordering::SeqCst);
        let handler = handler.clone();
        async move { Ok::<_, Infallible>(service_fn(handler)) }
    });
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = Server::from_tcp(listener)
        .unwrap()
        .serve(make_service)
        .with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        });
    tokio::spawn(async move {
        let _ = server.await;
    });
    TestServer {
        endpoint: format!("http://{address}"),
        shutdown: Some(shutdown_tx),
    }
}

fn test_timeouts() -> RequestTimeouts {
    RequestTimeouts::new(
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(5),
    )
}

#[test]
fn timeout_validation_rejects_an_unrepresentable_deadline() {
    let timeouts = RequestTimeouts::new(
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::MAX,
    );
    assert!(matches!(
        timeouts.validate(),
        Err(BridgeError::InvalidTimeout(_))
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn persistent_hyper_client_reuses_connections() {
    let connections = Arc::new(AtomicUsize::new(0));
    let requests = Arc::new(AtomicUsize::new(0));
    let requests_for_server = requests.clone();
    let server = start_server(connections.clone(), move |_request| {
        requests_for_server.fetch_add(1, Ordering::SeqCst);
        async {
            Ok(Response::builder()
                .header(hyper::header::CONTENT_LENGTH, "2")
                .body(Body::from("{}"))
                .unwrap())
        }
    })
    .await;
    let bridge = HttpBridge::new(&server.endpoint).unwrap();

    bridge
        .check_health("/health", test_timeouts(), None)
        .await
        .unwrap();
    bridge
        .check_health("/health", test_timeouts(), None)
        .await
        .unwrap();

    assert_eq!(requests.load(Ordering::SeqCst), 2);
    assert_eq!(
        connections.load(Ordering::SeqCst),
        1,
        "Hyper should reuse its connection"
    );
}

#[tokio::test]
async fn buffered_post_preserves_non_success_status_headers_and_body() {
    let server = start_server(Arc::new(AtomicUsize::new(0)), |_request| async {
        Ok(Response::builder()
            .status(StatusCode::TOO_MANY_REQUESTS)
            .header(CONTENT_TYPE, "application/json")
            .header("retry-after", "3")
            .body(Body::from(r#"{"error":{"message":"busy"}}"#))
            .unwrap())
    })
    .await;
    let bridge = HttpBridge::new(&server.endpoint).unwrap();

    let response = bridge
        .post_json_buffered(
            "/v1/chat/completions",
            b"{}".to_vec(),
            test_timeouts(),
            None,
            1024,
        )
        .await
        .unwrap();

    assert_eq!(response.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers.get("retry-after").unwrap(), "3");
    assert_eq!(response.body, br#"{"error":{"message":"busy"}}"#);
}

#[tokio::test]
async fn raw_post_preserves_chunks_and_cancellation_interrupts_idle_body() {
    let body_polls = Arc::new(AtomicUsize::new(0));
    let observed_polls = body_polls.clone();
    let server = start_server(Arc::new(AtomicUsize::new(0)), move |_request| {
        let observed_polls = observed_polls.clone();
        async move {
            let chunks = futures::stream::unfold(0usize, move |index| {
                let observed_polls = observed_polls.clone();
                async move {
                    if index == 0 {
                        observed_polls.fetch_add(1, Ordering::SeqCst);
                        return Some((
                            Ok::<_, Infallible>(Bytes::from_static(b"data: first\n\n")),
                            1,
                        ));
                    }
                    futures::future::pending().await
                }
            });
            Ok(Response::builder()
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::wrap_stream(chunks))
                .unwrap())
        }
    })
    .await;
    let bridge = HttpBridge::new(&server.endpoint).unwrap();
    let cancellation = Cancellation::default();
    let mut response = bridge
        .post_json_raw(
            "/v1/chat/completions",
            b"{}".to_vec(),
            test_timeouts(),
            Some(cancellation.clone()),
        )
        .await
        .unwrap();

    assert_eq!(
        response.body.next().await.unwrap().unwrap(),
        b"data: first\n\n"
    );
    assert_eq!(body_polls.load(Ordering::SeqCst), 1);

    let task = tokio::spawn(async move { response.body.next().await });
    tokio::time::sleep(Duration::from_millis(10)).await;
    cancellation.cancel();
    let result = tokio::time::timeout(Duration::from_millis(250), task)
        .await
        .expect("cancellation should wake raw body polling")
        .unwrap()
        .unwrap();
    assert!(matches!(result, Err(BridgeError::Cancelled)));
}

#[tokio::test]
async fn sse_decoder_handles_single_byte_network_chunks() {
    let connections = Arc::new(AtomicUsize::new(0));
    let methods = Arc::new(std::sync::Mutex::new(Vec::new()));
    let methods_for_server = methods.clone();
    let payload = b": heartbeat\r\n\r\ndata: {\"text\":\"hello\"}\r\n\r\ndata: [DONE]\n\n";
    let server = start_server(connections, move |request| {
        methods_for_server
            .lock()
            .unwrap()
            .push(request.method().clone());
        let chunks = payload
            .iter()
            .copied()
            .map(|byte| Ok::<_, Infallible>(Bytes::copy_from_slice(&[byte])));
        async move {
            Ok(Response::builder()
                .header(CONTENT_TYPE, "text/event-stream")
                .body(Body::wrap_stream(futures::stream::iter(chunks)))
                .unwrap())
        }
    })
    .await;
    let bridge = HttpBridge::new(&server.endpoint).unwrap();
    let response = bridge
        .post_json_sse(
            "/v1/chat/completions",
            b"{}".to_vec(),
            test_timeouts(),
            None,
        )
        .await
        .unwrap();
    assert_eq!(response.status, StatusCode::OK);
    assert_eq!(
        response.headers.get(CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );
    let events = response.events.collect::<Vec<_>>().await;
    assert_eq!(
        events.into_iter().collect::<Result<Vec<_>, _>>().unwrap(),
        vec![b"{\"text\":\"hello\"}".to_vec(), b"[DONE]".to_vec()]
    );
    assert_eq!(&*methods.lock().unwrap(), &[Method::POST]);
}

#[tokio::test]
async fn terminal_event_drains_the_remaining_body_for_pool_reuse() {
    let polled = Arc::new(AtomicUsize::new(0));
    let observed = polled.clone();
    let chunks = futures::stream::unfold(0usize, move |index| {
        let observed = observed.clone();
        async move {
            let chunk = match index {
                0 => Bytes::from_static(b"data: [DONE]\n\n"),
                1 => Bytes::from_static(b": trailer one\n\n"),
                2 => Bytes::from_static(b": trailer two\n\n"),
                _ => return None,
            };
            if index > 0 {
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            observed.fetch_add(1, Ordering::SeqCst);
            Some((Ok::<_, Infallible>(chunk), index + 1))
        }
    });
    let cancellation = Cancellation::default();
    let mut decoded = decode_sse_body(
        Body::wrap_stream(chunks),
        1024,
        Instant::now() + Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Some(cancellation.clone()),
    );

    assert_eq!(decoded.next().await.unwrap().unwrap(), b"[DONE]");
    cancellation.cancel();
    drop(decoded);
    tokio::time::timeout(Duration::from_secs(1), async {
        while polled.load(Ordering::SeqCst) != 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("terminal drain should consume the response body through EOF");
}

#[tokio::test]
async fn decoder_is_pull_based_and_applies_backpressure() {
    let polls = Arc::new(AtomicUsize::new(0));
    let polls_for_stream = polls.clone();
    let chunks = futures::stream::unfold(0usize, move |index| {
        let polls = polls_for_stream.clone();
        async move {
            if index >= 3 {
                return None;
            }
            polls.fetch_add(1, Ordering::SeqCst);
            Some((
                Ok::<_, Infallible>(Bytes::from(format!("data: {index}\n\n"))),
                index + 1,
            ))
        }
    });
    let body = Body::wrap_stream(chunks);
    let mut events = decode_sse_body(
        body,
        1024,
        Instant::now() + Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(1),
        None,
    );

    assert_eq!(polls.load(Ordering::SeqCst), 0);
    assert_eq!(events.next().await.unwrap().unwrap(), b"0");
    assert_eq!(polls.load(Ordering::SeqCst), 1);
    tokio::task::yield_now().await;
    assert_eq!(polls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn oversized_unterminated_event_fails_closed() {
    let body = Body::from(format!("data: {}", "x".repeat(64)));
    let mut events = decode_sse_body(
        body,
        32,
        Instant::now() + Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(1),
        None,
    );
    assert!(matches!(
        events.next().await.unwrap(),
        Err(BridgeError::SseBufferExceeded { limit: 32 })
    ));
}

#[tokio::test]
async fn large_network_chunk_with_small_events_respects_event_limit() {
    let body = Body::from("data: 0\n\ndata: 1\n\ndata: 2\n\n");
    let events = decode_sse_body(
        body,
        12,
        Instant::now() + Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(1),
        None,
    )
    .collect::<Vec<_>>()
    .await;

    assert_eq!(
        events.into_iter().collect::<Result<Vec<_>, _>>().unwrap(),
        vec![b"0".to_vec(), b"1".to_vec(), b"2".to_vec()]
    );
}

#[tokio::test]
async fn cancellation_interrupts_an_idle_body() {
    let body = Body::wrap_stream(futures::stream::pending::<Result<Bytes, Infallible>>());
    let cancellation = Cancellation::default();
    let mut events = decode_sse_body(
        body,
        1024,
        Instant::now() + Duration::from_secs(5),
        Duration::from_secs(5),
        Duration::from_secs(5),
        Some(cancellation.clone()),
    );
    let task = tokio::spawn(async move { events.next().await });
    tokio::time::sleep(Duration::from_millis(10)).await;
    cancellation.cancel();
    let result = tokio::time::timeout(Duration::from_millis(250), task)
        .await
        .expect("cancellation should wake body polling")
        .unwrap()
        .unwrap();
    assert!(matches!(result, Err(BridgeError::Cancelled)));
}

#[tokio::test]
async fn cancellation_preempts_events_buffered_in_one_network_chunk() {
    let body = Body::from("data: first\n\ndata: second\n\ndata: third\n\n");
    let cancellation = Cancellation::default();
    let mut events = decode_sse_body(
        body,
        1024,
        Instant::now() + Duration::from_secs(2),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Some(cancellation.clone()),
    );

    assert_eq!(events.next().await.unwrap().unwrap(), b"first");
    cancellation.cancel();
    assert!(matches!(
        events.next().await.unwrap(),
        Err(BridgeError::Cancelled)
    ));
}

#[tokio::test]
async fn total_deadline_preempts_events_buffered_in_one_network_chunk() {
    let body = Body::from("data: first\n\ndata: second\n\ndata: third\n\n");
    let total_deadline = Instant::now() + Duration::from_millis(50);
    let mut events = decode_sse_body(
        body,
        1024,
        total_deadline,
        Duration::from_secs(1),
        Duration::from_secs(1),
        None,
    );

    assert_eq!(events.next().await.unwrap().unwrap(), b"first");
    tokio::time::sleep_until(total_deadline + Duration::from_millis(1)).await;
    assert!(matches!(
        events.next().await.unwrap(),
        Err(BridgeError::TotalTimeout)
    ));
}

#[tokio::test]
async fn non_success_status_retains_the_upstream_body() {
    let connections = Arc::new(AtomicUsize::new(0));
    let server = start_server(connections, |_request| async {
        Ok(Response::builder()
            .status(StatusCode::BAD_REQUEST)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"error":{"message":"bad request"}}"#))
            .unwrap())
    })
    .await;
    let bridge = HttpBridge::new(&server.endpoint).unwrap();
    let error = match bridge
        .post_json_sse(
            "/v1/chat/completions",
            b"{}".to_vec(),
            test_timeouts(),
            None,
        )
        .await
    {
        Ok(_) => panic!("upstream error should not become a successful stream"),
        Err(error) => error,
    };
    assert_eq!(error.upstream_status(), Some(StatusCode::BAD_REQUEST));
    assert_eq!(
        error.upstream_body().unwrap(),
        br#"{"error":{"message":"bad request"}}"#
    );
}

#[test]
fn endpoint_and_path_are_restricted_to_the_managed_origin() {
    assert!(HttpBridge::new("https://example.com").is_err());
    assert!(HttpBridge::new("http://127.0.0.1:8000/base").is_err());
    let bridge = HttpBridge::new("http://127.0.0.1:8000").unwrap();
    assert!(bridge.uri("http://attacker.invalid/").is_err());
    assert_eq!(
        bridge.uri("/health?probe=1").unwrap().to_string(),
        "http://127.0.0.1:8000/health?probe=1"
    );
}

/// An event stream whose headers, first event and later events each wait for
/// the given time.
async fn slow_stream(
    headers_after: Duration,
    first_after: Duration,
    next_after: Duration,
) -> TestServer {
    start_server(Arc::new(AtomicUsize::new(0)), move |_request| async move {
        tokio::time::sleep(headers_after).await;
        let events = futures::stream::unfold(0usize, move |index| async move {
            tokio::time::sleep(if index == 0 { first_after } else { next_after }).await;
            let event: &'static [u8] = match index {
                0 => b"data: one\n\n",
                1 => b"data: two\n\n",
                2 => b"data: [DONE]\n\n",
                _ => return None,
            };
            Some((Ok::<_, Infallible>(Bytes::from_static(event)), index + 1))
        });
        Ok(Response::builder()
            .header(CONTENT_TYPE, "text/event-stream")
            .body(Body::wrap_stream(events))
            .unwrap())
    })
    .await
}

const NOW: Duration = Duration::ZERO;
/// Longer than the idle limit of [`queued_timeouts`], far below its others.
const A_WHILE: Duration = Duration::from_millis(400);

/// Output may take its time to start, but not to continue.
fn queued_timeouts() -> RequestTimeouts {
    let total = Duration::from_secs(20);
    RequestTimeouts::new(total, Duration::from_millis(150), total).with_first_body(total)
}

/// The events of a raw and a decoded stream, or how it failed.
async fn both_streams(server: &TestServer) -> [Result<Vec<u8>, BridgeError>; 2] {
    let bridge = HttpBridge::new(&server.endpoint).unwrap();
    let raw = bridge
        .post_json_raw("/v1/completions", b"{}".to_vec(), queued_timeouts(), None)
        .await
        .unwrap();
    let decoded = bridge
        .post_json_sse("/v1/completions", b"{}".to_vec(), queued_timeouts(), None)
        .await
        .unwrap();
    let mut results = [Ok(Vec::new()), Ok(Vec::new())];
    for (mut stream, result) in [raw.body, decoded.events].into_iter().zip(&mut results) {
        while let Some(chunk) = stream.next().await {
            match (chunk, result.as_mut()) {
                (Ok(chunk), Ok(all)) => all.extend(chunk),
                (Err(error), _) => {
                    *result = Err(error);
                    break;
                }
                (Ok(_), Err(_)) => unreachable!("the loop ends at the first error"),
            }
        }
    }
    results
}

#[tokio::test]
async fn a_queued_stream_may_wait_for_its_first_output() {
    // SGLang holds the headers back until the first token; vLLM sends them at
    // once and is then silent. Neither is stuck.
    for (headers_after, first_after) in [(A_WHILE, NOW), (NOW, A_WHILE)] {
        let server = slow_stream(headers_after, first_after, NOW).await;
        let [raw, decoded] = both_streams(&server).await;
        assert_eq!(raw.unwrap(), b"data: one\n\ndata: two\n\ndata: [DONE]\n\n");
        assert_eq!(decoded.unwrap(), b"onetwo[DONE]");
    }
}

#[tokio::test]
async fn a_stream_that_falls_silent_after_its_first_output_is_stuck() {
    let server = slow_stream(NOW, NOW, A_WHILE).await;
    for result in both_streams(&server).await {
        assert!(
            matches!(result, Err(BridgeError::IdleBodyTimeout)),
            "{result:?}"
        );
    }
}
