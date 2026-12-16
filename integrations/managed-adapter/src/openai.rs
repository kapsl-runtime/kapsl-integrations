//! Serving the protocol's inference methods from an OpenAI-compatible HTTP
//! server (vLLM, SGLang).
//!
//! A tensor request carries a UTF-8 prompt and becomes a completion request,
//! or a chat request when the prompt is the engine's chat envelope. An OpenAI
//! wire request is relayed unchanged. Moved from the engine's managed vLLM
//! engine (kapsl-managed-servers `wire.rs`, `server/wire.rs`, `inference.rs`).

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use futures::StreamExt;
use kapsl_engine_api::{
    BinaryTensorPacket, EngineError, InferenceRequest, OpenAiWireFormat, OpenAiWireHeader,
    OpenAiWireHeaderName, OpenAiWireRequest, OpenAiWireResponse, OpenAiWireResponseHead,
    TensorDtype,
};
use kapsl_managed_abi::{ErrorCode, Failure, Input, Output, Request};

use crate::bridge::{BridgeError, HttpBridge, RequestTimeouts};
use crate::{failure, Cancellation, StreamSink};

/// The engine wraps an OpenAI chat request it sends as a tensor in a JSON
/// envelope with this key set to `true`. Kept for the tensor path; requests
/// that arrive as OpenAI wire requests do not use it.
pub const TENSOR_CHAT_MARKER: &str = "__kapsl_managed_vllm_chat_v1";

/// A request's budget when the engine sets no `timeout_ms`.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
/// How long a response body may stay silent once it has started.
pub const IDLE_BODY_TIMEOUT: Duration = Duration::from_secs(30);
/// The largest unary OpenAI wire response relayed.
pub const MAX_WIRE_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Tokens the tensor path sends when the request names no limit.
pub const DEFAULT_MAX_TOKENS: u32 = 256;

/// How the server answers, which decides how long to wait for its headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reply {
    /// One JSON body. vLLM and SGLang send its headers only once the whole
    /// completion is generated, so the header wait is the whole budget.
    Unary,
    /// Server-sent events. SGLang sends the headers with the first token, and
    /// vLLM sends them at once but then nothing until the first token. Either
    /// way a request that waits in the server's queue is silent, so that wait
    /// is the whole budget too. Silence after the first chunk is a stall.
    Stream,
}

pub fn request_timeouts(timeout_ms: Option<u64>, reply: Reply) -> RequestTimeouts {
    let total = timeout_ms
        .filter(|timeout_ms| *timeout_ms > 0)
        .map(Duration::from_millis)
        .unwrap_or(DEFAULT_REQUEST_TIMEOUT);
    let timeouts = RequestTimeouts::new(total, IDLE_BODY_TIMEOUT.min(total), total);
    match reply {
        Reply::Unary => timeouts,
        Reply::Stream => timeouts.with_first_body(total),
    }
}

fn backend(message: impl Into<String>) -> Failure {
    failure(ErrorCode::BackendError, message)
}

fn invalid(message: impl Into<String>) -> Failure {
    failure(ErrorCode::InvalidArgument, message)
}

fn engine_failure(error: EngineError) -> Failure {
    backend(error.to_string())
}

/// Whether the connection to the server failed, as opposed to the server
/// answering badly.
pub fn is_transport_failure(error: &BridgeError) -> bool {
    matches!(error, BridgeError::Request(_) | BridgeError::Body(_))
}

pub fn bridge_failure(error: BridgeError, context: &str) -> Failure {
    match error {
        BridgeError::Cancelled => failure(
            ErrorCode::Cancelled,
            format!("{context}: request was cancelled"),
        ),
        BridgeError::UpstreamStatus { status, body } => backend(format!(
            "{context}: upstream HTTP {status}: {}",
            String::from_utf8_lossy(&body),
        )),
        error => backend(format!("{context}: {error}")),
    }
}

/// The path and JSON body of the OpenAI request for a tensor prompt, and
/// whether it is a chat request.
pub fn completion_request(
    served_model_name: &str,
    request: &InferenceRequest,
    stream: bool,
) -> Result<(&'static str, Vec<u8>, bool), Failure> {
    if request.input.dtype != TensorDtype::Utf8 {
        return Err(invalid(format!(
            "an OpenAI-compatible server expects a UTF-8 prompt tensor, got {}",
            request.input.dtype
        )));
    }
    let prompt = std::str::from_utf8(&request.input.data)
        .map_err(|error| invalid(format!("prompt is not UTF-8: {error}")))?;
    let envelope = serde_json::from_str::<serde_json::Value>(prompt).ok();
    let messages = envelope.as_ref().and_then(|value| {
        value
            .get(TENSOR_CHAT_MARKER)
            .and_then(serde_json::Value::as_bool)
            .filter(|enabled| *enabled)
            .and_then(|_| value.get("messages"))
            .cloned()
    });
    let chat = messages.is_some();
    let mut payload = match messages {
        Some(messages) => serde_json::json!({
            "model": served_model_name,
            "messages": messages,
            "stream": stream,
        }),
        None => serde_json::json!({
            "model": served_model_name,
            "prompt": prompt,
            "stream": stream,
        }),
    };
    let path = if chat {
        if let Some(stop) = envelope
            .as_ref()
            .and_then(|value| value.get("stop"))
            .filter(|stop| !stop.as_array().is_some_and(Vec::is_empty))
        {
            payload["stop"] = stop.clone();
        }
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    };
    let metadata = request.metadata.as_ref();
    payload["max_tokens"] = serde_json::json!(metadata
        .and_then(|value| value.max_new_tokens)
        .unwrap_or(DEFAULT_MAX_TOKENS));
    if let Some(value) = metadata.and_then(|value| value.temperature) {
        payload["temperature"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.top_p) {
        payload["top_p"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.top_k) {
        payload["top_k"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.repetition_penalty) {
        payload["repetition_penalty"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.seed) {
        payload["seed"] = serde_json::json!(value);
    }
    if let Some(value) = metadata.and_then(|value| value.stop_token_ids.as_ref()) {
        payload["stop_token_ids"] = serde_json::json!(value);
    }
    let body = serde_json::to_vec(&payload)
        .map_err(|error| backend(format!("serialize the OpenAI request: {error}")))?;
    Ok((path, body, chat))
}

/// A UTF-8 text tensor; empty text is a backend failure.
pub fn text_packet(text: String) -> Result<BinaryTensorPacket, Failure> {
    if text.is_empty() {
        return Err(backend("the server returned an empty completion"));
    }
    let data = text.into_bytes();
    BinaryTensorPacket::new(vec![1, data.len() as i64], TensorDtype::Utf8, data)
        .map_err(engine_failure)
}

/// The text of the first choice of a unary completion or chat response.
pub fn completion_text(value: &serde_json::Value, chat: bool) -> Result<String, Failure> {
    let choice = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|choices| choices.first())
        .ok_or_else(|| backend("the server's response has no choices"))?;
    let text = if chat {
        choice
            .get("message")
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
    } else {
        choice.get("text").and_then(serde_json::Value::as_str)
    };
    text.map(str::to_string)
        .ok_or_else(|| backend("the server's response has no textual completion"))
}

/// The text delta of one streamed event: `None` for an event without text.
pub fn stream_event_text(data: &[u8], chat: bool) -> Result<Option<String>, Failure> {
    let value: serde_json::Value = serde_json::from_slice(data)
        .map_err(|error| backend(format!("decode a stream event: {error}")))?;
    if let Some(upstream_error) = value.get("error") {
        return Err(backend(format!(
            "the stream returned an upstream error: {upstream_error}"
        )));
    }
    let choice = value
        .get("choices")
        .and_then(serde_json::Value::as_array)
        .and_then(|choices| choices.first());
    let text = if chat {
        choice
            .and_then(|choice| choice.get("delta"))
            .and_then(|delta| delta.get("content"))
            .and_then(serde_json::Value::as_str)
    } else {
        choice
            .and_then(|choice| choice.get("text"))
            .and_then(serde_json::Value::as_str)
    };
    Ok(text.filter(|text| !text.is_empty()).map(str::to_string))
}

/// The response head relayed to the engine: only the headers the OpenAI
/// wire contract names.
pub fn wire_response_head(
    status: hyper::StatusCode,
    headers: &hyper::HeaderMap,
) -> Result<OpenAiWireResponseHead, Failure> {
    let mut forwarded = Vec::new();
    for (source, target) in [
        (
            hyper::header::CONTENT_TYPE,
            OpenAiWireHeaderName::ContentType,
        ),
        (
            hyper::header::CACHE_CONTROL,
            OpenAiWireHeaderName::CacheControl,
        ),
        (
            hyper::header::HeaderName::from_static("x-request-id"),
            OpenAiWireHeaderName::RequestId,
        ),
        (hyper::header::RETRY_AFTER, OpenAiWireHeaderName::RetryAfter),
        (
            hyper::header::HeaderName::from_static("openai-processing-ms"),
            OpenAiWireHeaderName::ProcessingMilliseconds,
        ),
    ] {
        for value in headers.get_all(source).iter() {
            forwarded.push(
                OpenAiWireHeader::new(target, value.as_bytes().to_vec()).map_err(engine_failure)?,
            );
        }
    }
    OpenAiWireResponseHead::new(status.as_u16(), forwarded).map_err(engine_failure)
}

/// Rough token count of generated text, for the `metrics` counters.
pub fn estimate_tokens(text: &str) -> u64 {
    (text.chars().count() as u64).div_ceil(4)
}

/// Counters the adapter reports through `metrics`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counters {
    pub requests: u64,
    pub errors: u64,
    pub generated_tokens: u64,
}

/// One OpenAI-compatible server and what the adapter counted about it.
pub struct OpenAiServer {
    bridge: HttpBridge,
    served_model_name: String,
    requests: AtomicU64,
    errors: AtomicU64,
    generated_tokens: AtomicU64,
    /// Set when a request could not reach the server; cleared by the next
    /// successful health probe. `health` reports it.
    suspect: AtomicBool,
}

impl OpenAiServer {
    pub fn new(endpoint: &str, served_model_name: impl Into<String>) -> Result<Self, BridgeError> {
        Ok(Self {
            bridge: HttpBridge::new(endpoint)?,
            served_model_name: served_model_name.into(),
            requests: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            generated_tokens: AtomicU64::new(0),
            suspect: AtomicBool::new(false),
        })
    }

    pub fn bridge(&self) -> &HttpBridge {
        &self.bridge
    }

    pub fn counters(&self) -> Counters {
        Counters {
            requests: self.requests.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
            generated_tokens: self.generated_tokens.load(Ordering::Relaxed),
        }
    }

    pub fn is_suspect(&self) -> bool {
        self.suspect.load(Ordering::Acquire)
    }

    /// Probes `path`; success clears a suspect mark.
    pub async fn probe(&self, path: &str, timeout: Duration) -> Result<(), BridgeError> {
        let timeouts = RequestTimeouts::new(timeout, timeout, timeout);
        self.bridge.check_health(path, timeouts, None).await?;
        self.suspect.store(false, Ordering::Release);
        Ok(())
    }

    fn failed(&self, error: BridgeError, context: &str) -> Failure {
        if is_transport_failure(&error) {
            self.suspect.store(true, Ordering::Release);
        }
        bridge_failure(error, context)
    }

    fn count<T>(&self, outcome: Result<T, Failure>) -> Result<T, Failure> {
        if outcome.is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        outcome
    }

    /// One unary request.
    pub async fn infer(&self, request: Request, cancel: Cancellation) -> Result<Output, Failure> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let outcome = match request.input {
            Input::Tensors(request) => self.infer_tensor(&request, cancel).await,
            Input::OpenaiWire(request) => self.infer_wire(request, cancel).await,
        };
        self.count(outcome)
    }

    /// One streamed request: text tensors, or the raw OpenAI response (head,
    /// then body chunks).
    pub async fn infer_stream(
        &self,
        request: Request,
        sink: &StreamSink,
        cancel: Cancellation,
    ) -> Result<(), Failure> {
        self.requests.fetch_add(1, Ordering::Relaxed);
        let outcome = match request.input {
            Input::Tensors(request) => self.stream_tensor(&request, sink, cancel).await,
            Input::OpenaiWire(request) => self.stream_wire(request, sink, cancel).await,
        };
        self.count(outcome)
    }

    async fn infer_tensor(
        &self,
        request: &InferenceRequest,
        cancel: Cancellation,
    ) -> Result<Output, Failure> {
        let (path, body, chat) = completion_request(&self.served_model_name, request, false)?;
        let timeout_ms = request.metadata.as_ref().and_then(|value| value.timeout_ms);
        let response = self
            .bridge
            .post_json_buffered(
                path,
                body,
                request_timeouts(timeout_ms, Reply::Unary),
                Some(cancel),
                MAX_WIRE_RESPONSE_BYTES,
            )
            .await
            .map_err(|error| self.failed(error, "dispatch the request"))?;
        if !response.status.is_success() {
            return Err(backend(format!(
                "the server returned HTTP {}: {}",
                response.status,
                String::from_utf8_lossy(&response.body)
            )));
        }
        let value: serde_json::Value = serde_json::from_slice(&response.body)
            .map_err(|error| backend(format!("decode the server's response: {error}")))?;
        let text = completion_text(&value, chat)?;
        self.generated_tokens
            .fetch_add(estimate_tokens(&text), Ordering::Relaxed);
        text_packet(text).map(Output::Tensor)
    }

    async fn infer_wire(
        &self,
        request: OpenAiWireRequest,
        cancel: Cancellation,
    ) -> Result<Output, Failure> {
        if request.format != OpenAiWireFormat::Json {
            return Err(invalid(
                "unary OpenAI wire inference requires the JSON format",
            ));
        }
        let timeout_ms = request.metadata.as_ref().and_then(|value| value.timeout_ms);
        let response = self
            .bridge
            .post_json_buffered(
                request.endpoint.path(),
                request.body,
                request_timeouts(timeout_ms, Reply::Unary),
                Some(cancel),
                MAX_WIRE_RESPONSE_BYTES,
            )
            .await
            .map_err(|error| self.failed(error, "dispatch the OpenAI wire request"))?;
        if !response.status.is_success() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Output::OpenaiWire(OpenAiWireResponse {
            head: wire_response_head(response.status, &response.headers)?,
            body: response.body,
        }))
    }

    async fn stream_tensor(
        &self,
        request: &InferenceRequest,
        sink: &StreamSink,
        cancel: Cancellation,
    ) -> Result<(), Failure> {
        let (path, body, chat) = completion_request(&self.served_model_name, request, true)?;
        let timeout_ms = request.metadata.as_ref().and_then(|value| value.timeout_ms);
        let response = self
            .bridge
            .post_json_sse(
                path,
                body,
                request_timeouts(timeout_ms, Reply::Stream),
                Some(cancel),
            )
            .await
            .map_err(|error| self.failed(error, "dispatch the stream"))?;
        let mut events = response.events;
        while let Some(event) = events.next().await {
            let data = event.map_err(|error| self.failed(error, "read the stream"))?;
            if data == b"[DONE]" {
                return Ok(());
            }
            if data.is_empty() {
                continue;
            }
            if let Some(text) = stream_event_text(&data, chat)? {
                self.generated_tokens
                    .fetch_add(estimate_tokens(&text), Ordering::Relaxed);
                sink.send(Output::Tensor(text_packet(text)?))?;
            }
        }
        Err(backend("the stream ended before the terminal [DONE] event"))
    }

    async fn stream_wire(
        &self,
        request: OpenAiWireRequest,
        sink: &StreamSink,
        cancel: Cancellation,
    ) -> Result<(), Failure> {
        if request.format != OpenAiWireFormat::ServerSentEvents {
            return Err(invalid(
                "streaming OpenAI wire inference requires the SSE format",
            ));
        }
        let timeout_ms = request.metadata.as_ref().and_then(|value| value.timeout_ms);
        let response = self
            .bridge
            .post_json_raw(
                request.endpoint.path(),
                request.body,
                request_timeouts(timeout_ms, Reply::Stream),
                Some(cancel),
            )
            .await
            .map_err(|error| self.failed(error, "dispatch the OpenAI wire stream"))?;
        if !response.status.is_success() {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        sink.send(Output::OpenaiHead(wire_response_head(
            response.status,
            &response.headers,
        )?))?;
        let mut body = response.body;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|error| self.failed(error, "read the OpenAI wire stream"))?;
            if !chunk.is_empty() {
                sink.send(Output::OpenaiChunk(chunk))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
