//! The OpenAI translation, unit by unit and against a local HTTP server.

use std::convert::Infallible;
use std::net::TcpListener;
use std::time::Duration;

use hyper::service::{make_service_fn, service_fn};
use hyper::{Body, Response as HttpResponse, Server, StatusCode};
use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, OpenAiWireEndpoint, OpenAiWireFormat, OpenAiWireRequest,
    RequestMetadata, TensorDtype,
};
use kapsl_managed_abi::{ErrorCode, Input, Output, Request, Response};

use super::*;
use crate::server::capture;
use crate::Cancellation;

fn prompt(text: &str, metadata: Option<RequestMetadata>) -> InferenceRequest {
    let data = text.as_bytes().to_vec();
    let mut request = InferenceRequest::new(
        BinaryTensorPacket::new(vec![1, data.len() as i64], TensorDtype::Utf8, data).unwrap(),
    );
    request.metadata = metadata;
    request
}

fn json(body: &[u8]) -> serde_json::Value {
    serde_json::from_slice(body).unwrap()
}

#[test]
fn a_plain_prompt_becomes_a_completion_request() {
    let metadata = RequestMetadata {
        max_new_tokens: Some(8),
        temperature: Some(0.5),
        seed: Some(3),
        ..RequestMetadata::default()
    };
    let (path, body, chat) =
        completion_request("served", &prompt("Hello", Some(metadata)), false).unwrap();
    assert_eq!(path, "/v1/completions");
    assert!(!chat);
    let body = json(&body);
    assert_eq!(body["model"], "served");
    assert_eq!(body["prompt"], "Hello");
    assert_eq!(body["stream"], false);
    assert_eq!(body["max_tokens"], 8);
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["seed"], 3);
    assert!(body.get("top_p").is_none());
}

#[test]
fn a_chat_envelope_becomes_a_chat_request() {
    let envelope = serde_json::json!({
        TENSOR_CHAT_MARKER: true,
        "messages": [{"role": "user", "content": "Hi"}],
        "stop": ["\n"],
    });
    let (path, body, chat) =
        completion_request("served", &prompt(&envelope.to_string(), None), true).unwrap();
    assert_eq!(path, "/v1/chat/completions");
    assert!(chat);
    let body = json(&body);
    assert_eq!(body["messages"][0]["content"], "Hi");
    assert_eq!(body["stop"][0], "\n");
    assert_eq!(body["stream"], true);
    assert_eq!(body["max_tokens"], DEFAULT_MAX_TOKENS);
}

#[test]
fn a_non_text_tensor_is_refused() {
    let request = InferenceRequest::new(
        BinaryTensorPacket::new(vec![1], TensorDtype::Float32, vec![0; 4]).unwrap(),
    );
    let error = completion_request("served", &request, false).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidArgument);
}

#[test]
fn completions_and_stream_events_are_read() {
    let chat = serde_json::json!({"choices": [{"message": {"content": "yes"}}]});
    assert_eq!(completion_text(&chat, true).unwrap(), "yes");
    let plain = serde_json::json!({"choices": [{"text": "no"}]});
    assert_eq!(completion_text(&plain, false).unwrap(), "no");
    assert!(completion_text(&serde_json::json!({}), false).is_err());

    let delta = br#"{"choices":[{"delta":{"content":"a"}}]}"#;
    assert_eq!(
        stream_event_text(delta, true).unwrap().as_deref(),
        Some("a")
    );
    let empty = br#"{"choices":[{"delta":{}}]}"#;
    assert_eq!(stream_event_text(empty, true).unwrap(), None);
    let failed = br#"{"error":{"message":"boom"}}"#;
    assert!(stream_event_text(failed, false).is_err());
}

#[test]
fn timeouts_follow_the_reply_kind() {
    let unary = request_timeouts(None, Reply::Unary);
    assert_eq!(unary.headers, DEFAULT_REQUEST_TIMEOUT);
    let stream = request_timeouts(Some(5_000), Reply::Stream);
    assert_eq!(stream.total, Duration::from_secs(5));
    assert_eq!(stream.headers, Duration::from_secs(5));
    // A streamed request may wait in the server's queue for its whole budget.
    // Once output has started, silence means the server is stuck.
    let long = request_timeouts(Some(120_000), Reply::Stream);
    assert_eq!(long.headers, Duration::from_secs(120));
    assert_eq!(long.first_body, Duration::from_secs(120));
    assert_eq!(long.idle_body, IDLE_BODY_TIMEOUT);
}

/// A server answering every request with `handler(path, body)`.
async fn serve(handler: fn(&str, &serde_json::Value) -> HttpResponse<Body>) -> String {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let make_service = make_service_fn(move |_| async move {
        Ok::<_, Infallible>(service_fn(
            move |request: hyper::Request<Body>| async move {
                let path = request.uri().path().to_string();
                let bytes = hyper::body::to_bytes(request.into_body()).await.unwrap();
                let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
                Ok::<_, Infallible>(handler(&path, &body))
            },
        ))
    });
    let server = Server::from_tcp(listener).unwrap().serve(make_service);
    tokio::spawn(async move {
        let _ = server.await;
    });
    format!("http://{address}")
}

fn openai_server(path: &str, body: &serde_json::Value) -> HttpResponse<Body> {
    match (path, body["stream"].as_bool()) {
        ("/v1/completions", Some(false)) => HttpResponse::builder()
            .header("content-type", "application/json")
            .header("x-request-id", "abc")
            .body(Body::from(r#"{"choices":[{"text":"four"}]}"#))
            .unwrap(),
        ("/v1/completions", Some(true)) => HttpResponse::builder()
            .header("content-type", "text/event-stream")
            .body(Body::from(
                "data: {\"choices\":[{\"text\":\"a\"}]}\n\n\
                 data: {\"choices\":[{\"text\":\"\"}]}\n\n\
                 data: {\"choices\":[{\"text\":\"b\"}]}\n\n\
                 data: [DONE]\n\n",
            ))
            .unwrap(),
        ("/v1/chat/completions", _) => HttpResponse::builder()
            .status(StatusCode::BAD_REQUEST)
            .header("content-type", "application/json")
            .header("set-cookie", "never=relayed")
            .body(Body::from(r#"{"error":{"message":"bad"}}"#))
            .unwrap(),
        _ => HttpResponse::builder()
            .status(StatusCode::NOT_FOUND)
            .body(Body::empty())
            .unwrap(),
    }
}

fn tensor(id: u64, text: &str) -> Request {
    Request {
        request_id: id,
        input: Input::Tensors(prompt(text, None)),
    }
}

fn wire(id: u64, endpoint: OpenAiWireEndpoint, format: OpenAiWireFormat, body: &str) -> Request {
    Request {
        request_id: id,
        input: Input::OpenaiWire(OpenAiWireRequest::new(
            endpoint,
            format,
            body.as_bytes().to_vec(),
        )),
    }
}

#[tokio::test]
async fn a_tensor_prompt_round_trips() {
    let server = OpenAiServer::new(&serve(openai_server).await, "served").unwrap();
    let output = server
        .infer(tensor(1, "2+2="), Cancellation::default())
        .await
        .unwrap();
    match output {
        Output::Tensor(packet) => assert_eq!(packet.data, b"four"),
        other => panic!("{other:?}"),
    }
    assert_eq!(server.counters().requests, 1);
    assert_eq!(server.counters().generated_tokens, 1);
}

#[tokio::test]
async fn a_tensor_stream_sends_only_text_events() {
    let server = OpenAiServer::new(&serve(openai_server).await, "served").unwrap();
    let (sink, frames) = capture::sink(2);
    server
        .infer_stream(tensor(2, "go"), &sink, Cancellation::default())
        .await
        .unwrap();
    let texts: Vec<Vec<u8>> = frames
        .responses()
        .into_iter()
        .map(|response| match response {
            Response::StreamChunk {
                output: Output::Tensor(packet),
                ..
            } => packet.data,
            other => panic!("{other:?}"),
        })
        .collect();
    assert_eq!(texts, vec![b"a".to_vec(), b"b".to_vec()]);
}

#[tokio::test]
async fn a_wire_request_relays_status_body_and_named_headers_only() {
    let server = OpenAiServer::new(&serve(openai_server).await, "served").unwrap();
    let output = server
        .infer(
            wire(
                3,
                OpenAiWireEndpoint::ChatCompletions,
                OpenAiWireFormat::Json,
                r#"{"model":"served","messages":[]}"#,
            ),
            Cancellation::default(),
        )
        .await
        .unwrap();
    let Output::OpenaiWire(response) = output else {
        panic!("{output:?}")
    };
    assert_eq!(response.head.status, 400);
    assert_eq!(response.body, br#"{"error":{"message":"bad"}}"#);
    let names: Vec<_> = response.head.headers.iter().map(|h| h.name).collect();
    assert_eq!(names, vec![OpenAiWireHeaderName::ContentType]);
}

#[tokio::test]
async fn a_wire_stream_sends_the_head_then_the_body() {
    let server = OpenAiServer::new(&serve(openai_server).await, "served").unwrap();
    let (sink, frames) = capture::sink(4);
    server
        .infer_stream(
            wire(
                4,
                OpenAiWireEndpoint::Completions,
                OpenAiWireFormat::ServerSentEvents,
                r#"{"model":"served","prompt":"x","stream":true}"#,
            ),
            &sink,
            Cancellation::default(),
        )
        .await
        .unwrap();
    let responses = frames.responses();
    assert!(matches!(
        &responses[0],
        Response::StreamChunk { sequence: 0, output: Output::OpenaiHead(head), .. } if head.status == 200
    ));
    let body: Vec<u8> = responses[1..]
        .iter()
        .flat_map(|response| match response {
            Response::StreamChunk {
                output: Output::OpenaiChunk(bytes),
                ..
            } => bytes.clone(),
            other => panic!("{other:?}"),
        })
        .collect();
    assert!(body.ends_with(b"data: [DONE]\n\n"));
}

#[tokio::test]
async fn the_wrong_wire_format_is_refused() {
    let server = OpenAiServer::new(&serve(openai_server).await, "served").unwrap();
    let error = server
        .infer(
            wire(
                5,
                OpenAiWireEndpoint::Completions,
                OpenAiWireFormat::ServerSentEvents,
                "{}",
            ),
            Cancellation::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidArgument);
    assert_eq!(server.counters().errors, 1);
}

#[tokio::test]
async fn an_unreachable_server_is_suspect_until_a_probe_succeeds() {
    let closed = {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        format!("http://{}", listener.local_addr().unwrap())
    };
    let server = OpenAiServer::new(&closed, "served").unwrap();
    let error = server
        .infer(tensor(6, "x"), Cancellation::default())
        .await
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::BackendError);
    assert!(server.is_suspect());
    assert!(server
        .probe("/health", Duration::from_secs(1))
        .await
        .is_err());
    assert!(server.is_suspect());
}
