//! Timeouts and limits of the bridge and of one request.

use super::{
    BridgeError, DEFAULT_CONNECT_TIMEOUT, DEFAULT_MAX_ERROR_BODY_BYTES,
    DEFAULT_MAX_SSE_BUFFER_BYTES, DEFAULT_POOL_IDLE_TIMEOUT,
};
use std::time::Duration;
use tokio::time::Instant;

/// Per-call deadlines. The asynchronous header deadline also covers acquiring
/// or establishing the pooled connection. `first_body` is how long the first
/// body chunk may take; `idle_body` applies after it and is reset by every
/// chunk, while `total` is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequestTimeouts {
    pub headers: Duration,
    pub first_body: Duration,
    pub idle_body: Duration,
    pub total: Duration,
}

impl RequestTimeouts {
    pub fn new(headers: Duration, idle_body: Duration, total: Duration) -> Self {
        Self {
            headers,
            first_body: idle_body,
            idle_body,
            total,
        }
    }

    /// Give the first body chunk its own limit.
    pub fn with_first_body(mut self, first_body: Duration) -> Self {
        self.first_body = first_body;
        self
    }

    pub fn validate(self) -> Result<Self, BridgeError> {
        if self.headers.is_zero()
            || self.first_body.is_zero()
            || self.idle_body.is_zero()
            || self.total.is_zero()
        {
            return Err(BridgeError::InvalidTimeout(
                "the managed server HTTP timeouts must be non-zero".to_string(),
            ));
        }
        if Instant::now().checked_add(self.total).is_none() {
            return Err(BridgeError::InvalidTimeout(
                "the managed server total HTTP timeout exceeds the platform deadline range"
                    .to_string(),
            ));
        }
        Ok(self)
    }
}

impl Default for RequestTimeouts {
    fn default() -> Self {
        Self {
            headers: Duration::from_secs(30),
            first_body: Duration::from_secs(30),
            idle_body: Duration::from_secs(30),
            total: Duration::from_secs(600),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BridgeConfig {
    pub connect_timeout: Duration,
    pub pool_idle_timeout: Duration,
    pub max_sse_buffer_bytes: usize,
    pub max_error_body_bytes: usize,
}

impl Default for BridgeConfig {
    fn default() -> Self {
        Self {
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            pool_idle_timeout: DEFAULT_POOL_IDLE_TIMEOUT,
            max_sse_buffer_bytes: DEFAULT_MAX_SSE_BUFFER_BYTES,
            max_error_body_bytes: DEFAULT_MAX_ERROR_BODY_BYTES,
        }
    }
}

impl BridgeConfig {
    pub fn validate(self) -> Result<Self, BridgeError> {
        if self.connect_timeout.is_zero() || self.pool_idle_timeout.is_zero() {
            return Err(BridgeError::InvalidTimeout(
                "the managed server connection and pool timeouts must be non-zero".to_string(),
            ));
        }
        if self.max_sse_buffer_bytes == 0 || self.max_error_body_bytes == 0 {
            return Err(BridgeError::InvalidLimit(
                "the managed server HTTP buffer limits must be non-zero".to_string(),
            ));
        }
        Ok(self)
    }
}
