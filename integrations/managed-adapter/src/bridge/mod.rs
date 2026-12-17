//! A pooled HTTP client for the adapter's OpenAI-compatible server, with
//! bounded SSE decoding.
//!
//! Moved from the engine's managed vLLM bridge (kapsl-managed-servers),
//! without its blocking compatibility client and its Prometheus telemetry: an
//! adapter process reaches the server only asynchronously and reports through
//! the protocol's `metrics`. SSE decoding polls the upstream Hyper body
//! directly: there is deliberately no intermediate task, channel or thread,
//! so downstream demand is the backpressure.

use futures::Stream;
use hyper::client::HttpConnector;
use hyper::header::{HeaderMap, CONTENT_TYPE};
use hyper::http::uri::PathAndQuery;
use hyper::{Body, Client, Method, Request, StatusCode, Uri};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::Instant;

use crate::Cancellation;

mod body;
mod config;
mod error;
mod sse;
use body::*;
pub use config::*;
pub use error::*;
use sse::*;

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const DEFAULT_POOL_IDLE_TIMEOUT: Duration = Duration::from_secs(90);
const DEFAULT_MAX_SSE_BUFFER_BYTES: usize = 1024 * 1024;
const DEFAULT_MAX_ERROR_BODY_BYTES: usize = 1024 * 1024;

/// The data fields of SSE events, one item per event.
pub type SseStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, BridgeError>> + Send + 'static>>;

/// Raw HTTP response-body chunks. The stream polls Hyper directly, so dropping
/// it cancels the upstream body without an intermediate task or channel.
pub type ByteStream = Pin<Box<dyn Stream<Item = Result<Vec<u8>, BridgeError>> + Send + 'static>>;

pub struct BufferedResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

pub struct RawResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: ByteStream,
}

pub struct SseResponse {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub events: SseStream,
}

/// Cloneable handle to one persistent connection pool for one server.
/// Cloning shares the pool; it does not construct a new client.
#[derive(Clone)]
pub struct HttpBridge {
    origin: Arc<Uri>,
    client: Client<HttpConnector, Body>,
    config: BridgeConfig,
}

impl HttpBridge {
    pub fn new(endpoint: impl AsRef<str>) -> Result<Self, BridgeError> {
        Self::with_config(endpoint, BridgeConfig::default())
    }

    pub fn with_config(
        endpoint: impl AsRef<str>,
        config: BridgeConfig,
    ) -> Result<Self, BridgeError> {
        let config = config.validate()?;
        let origin = endpoint
            .as_ref()
            .parse::<Uri>()
            .map_err(|error| BridgeError::InvalidEndpoint(error.to_string()))?;
        if origin.scheme_str() != Some("http") || origin.authority().is_none() {
            return Err(BridgeError::InvalidEndpoint(
                "the managed server endpoint must be an absolute http:// origin".to_string(),
            ));
        }
        if origin.path() != "/" && !origin.path().is_empty() {
            return Err(BridgeError::InvalidEndpoint(
                "the managed server endpoint must not contain a path".to_string(),
            ));
        }
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(config.connect_timeout));
        connector.set_nodelay(true);
        let client = Client::builder()
            .pool_idle_timeout(config.pool_idle_timeout)
            .pool_max_idle_per_host(16)
            .build(connector);
        Ok(Self {
            origin: Arc::new(origin),
            client,
            config,
        })
    }

    /// Probes an endpoint. Successful responses are drained so their
    /// connection can return to the pool.
    pub async fn check_health(
        &self,
        path: &str,
        timeouts: RequestTimeouts,
        cancellation: Option<Cancellation>,
    ) -> Result<(), BridgeError> {
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::GET)
            .uri(self.uri(path)?)
            .body(Body::empty())
            .map_err(|error| BridgeError::BuildRequest(error.to_string()))?;
        let response = self
            .send(request, timeouts, started, cancellation.as_ref())
            .await?;
        let status = response.status();
        let body = collect_body_bounded(
            response.into_body(),
            self.config.max_error_body_bytes,
            started + timeouts.total,
            timeouts.idle_body,
            cancellation,
        )
        .await?;
        if !status.is_success() {
            return Err(BridgeError::UpstreamStatus { status, body });
        }
        Ok(())
    }

    /// GETs a small document, such as Prometheus metrics, bounded by
    /// `maximum_body_bytes`.
    pub async fn get_buffered(
        &self,
        path: &str,
        timeouts: RequestTimeouts,
        maximum_body_bytes: usize,
    ) -> Result<BufferedResponse, BridgeError> {
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = Request::builder()
            .method(Method::GET)
            .uri(self.uri(path)?)
            .body(Body::empty())
            .map_err(|error| BridgeError::BuildRequest(error.to_string()))?;
        let response = self.send(request, timeouts, started, None).await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = collect_body_bounded(
            response.into_body(),
            maximum_body_bytes,
            started + timeouts.total,
            timeouts.idle_body,
            None,
        )
        .await?;
        Ok(BufferedResponse {
            status,
            headers,
            body,
        })
    }

    /// Starts an OpenAI-compatible SSE request. Only response headers are read
    /// eagerly. Each poll of `events` reads only enough upstream bytes to
    /// produce the next data event.
    pub async fn post_json_sse(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: RequestTimeouts,
        cancellation: Option<Cancellation>,
    ) -> Result<SseResponse, BridgeError> {
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = self.post_json(path, body)?;
        let response = self
            .send(request, timeouts, started, cancellation.as_ref())
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = response.into_body();
        let total_deadline = started + timeouts.total;
        if !status.is_success() {
            let body = collect_body_bounded(
                body,
                self.config.max_error_body_bytes,
                total_deadline,
                timeouts.idle_body,
                cancellation,
            )
            .await?;
            return Err(BridgeError::UpstreamStatus { status, body });
        }
        Ok(SseResponse {
            status,
            headers,
            events: decode_sse_body(
                body,
                self.config.max_sse_buffer_bytes,
                total_deadline,
                timeouts.first_body,
                timeouts.idle_body,
                cancellation,
            ),
        })
    }

    /// Sends an OpenAI-compatible request and collects its body without
    /// treating non-success statuses as transport failures, so the caller can
    /// relay the exact upstream status and JSON error. `maximum_body_bytes`
    /// bounds both successful and error responses.
    pub async fn post_json_buffered(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: RequestTimeouts,
        cancellation: Option<Cancellation>,
        maximum_body_bytes: usize,
    ) -> Result<BufferedResponse, BridgeError> {
        if maximum_body_bytes == 0 {
            return Err(BridgeError::InvalidLimit(
                "the managed server response body limit must be non-zero".to_string(),
            ));
        }
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = self.post_json(path, body)?;
        let response = self
            .send(request, timeouts, started, cancellation.as_ref())
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        let body = collect_body_bounded(
            response.into_body(),
            maximum_body_bytes,
            started + timeouts.total,
            timeouts.idle_body,
            cancellation,
        )
        .await?;
        Ok(BufferedResponse {
            status,
            headers,
            body,
        })
    }

    /// Starts a raw OpenAI-compatible response relay. Headers are returned
    /// eagerly for every HTTP status and body chunks stay demand-driven.
    pub async fn post_json_raw(
        &self,
        path: &str,
        body: Vec<u8>,
        timeouts: RequestTimeouts,
        cancellation: Option<Cancellation>,
    ) -> Result<RawResponse, BridgeError> {
        let timeouts = timeouts.validate()?;
        let started = Instant::now();
        let request = self.post_json(path, body)?;
        let response = self
            .send(request, timeouts, started, cancellation.as_ref())
            .await?;
        let status = response.status();
        let headers = response.headers().clone();
        Ok(RawResponse {
            status,
            headers,
            body: decode_raw_body(
                response.into_body(),
                started + timeouts.total,
                timeouts.first_body,
                timeouts.idle_body,
                cancellation,
            ),
        })
    }

    fn post_json(&self, path: &str, body: Vec<u8>) -> Result<Request<Body>, BridgeError> {
        Request::builder()
            .method(Method::POST)
            .uri(self.uri(path)?)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body))
            .map_err(|error| BridgeError::BuildRequest(error.to_string()))
    }

    fn uri(&self, path: &str) -> Result<Uri, BridgeError> {
        let path_and_query = path
            .parse::<PathAndQuery>()
            .map_err(|error| BridgeError::InvalidPath(error.to_string()))?;
        if !path_and_query.path().starts_with('/') {
            return Err(BridgeError::InvalidPath(
                "the managed server request path must start with '/'".to_string(),
            ));
        }
        Uri::builder()
            .scheme(
                self.origin
                    .scheme()
                    .expect("a validated origin has a scheme")
                    .clone(),
            )
            .authority(
                self.origin
                    .authority()
                    .expect("a validated origin has an authority")
                    .clone(),
            )
            .path_and_query(path_and_query)
            .build()
            .map_err(|error| BridgeError::InvalidPath(error.to_string()))
    }

    async fn send(
        &self,
        request: Request<Body>,
        timeouts: RequestTimeouts,
        started: Instant,
        cancellation: Option<&Cancellation>,
    ) -> Result<hyper::Response<Body>, BridgeError> {
        if cancellation.is_some_and(Cancellation::is_cancelled) {
            return Err(BridgeError::Cancelled);
        }
        let total_deadline = started + timeouts.total;
        let header_deadline = (started + timeouts.headers).min(total_deadline);
        let request = self.client.request(request);
        tokio::select! {
            result = request => {
                result.map_err(|error| BridgeError::Request(error.to_string()))
            }
            _ = tokio::time::sleep_until(header_deadline) => {
                if Instant::now() >= total_deadline {
                    Err(BridgeError::TotalTimeout)
                } else {
                    Err(BridgeError::HeaderTimeout)
                }
            }
            _ = cancelled(cancellation) => Err(BridgeError::Cancelled),
        }
    }
}

/// Resolves when `cancellation` is set; never without one.
async fn cancelled(cancellation: Option<&Cancellation>) {
    match cancellation {
        Some(cancellation) => cancellation.cancelled().await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests;
