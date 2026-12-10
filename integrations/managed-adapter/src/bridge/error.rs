//! The bridge's error type and how client errors map to it.

use hyper::StatusCode;
use std::error::Error;
use std::fmt;

#[derive(Debug)]
pub enum BridgeError {
    InvalidEndpoint(String),
    InvalidPath(String),
    InvalidTimeout(String),
    InvalidLimit(String),
    BuildRequest(String),
    Request(String),
    HeaderTimeout,
    IdleBodyTimeout,
    TotalTimeout,
    Cancelled,
    Body(String),
    SseBufferExceeded { limit: usize },
    ResponseBodyExceeded { limit: usize },
    UpstreamStatus { status: StatusCode, body: Vec<u8> },
}

#[cfg(test)]
impl BridgeError {
    pub(super) fn upstream_status(&self) -> Option<StatusCode> {
        match self {
            Self::UpstreamStatus { status, .. } => Some(*status),
            _ => None,
        }
    }

    pub(super) fn upstream_body(&self) -> Option<&[u8]> {
        match self {
            Self::UpstreamStatus { body, .. } => Some(body),
            _ => None,
        }
    }
}

impl fmt::Display for BridgeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEndpoint(message)
            | Self::InvalidPath(message)
            | Self::InvalidTimeout(message)
            | Self::InvalidLimit(message)
            | Self::BuildRequest(message)
            | Self::Request(message)
            | Self::Body(message) => formatter.write_str(message),
            Self::HeaderTimeout => {
                formatter.write_str("the managed server response headers timed out")
            }
            Self::IdleBodyTimeout => {
                formatter.write_str("the managed server response body became idle")
            }
            Self::TotalTimeout => formatter.write_str("the managed server request timed out"),
            Self::Cancelled => formatter.write_str("the managed server request was cancelled"),
            Self::SseBufferExceeded { limit } => write!(
                formatter,
                "the managed server SSE event exceeded the {limit}-byte buffer limit"
            ),
            Self::ResponseBodyExceeded { limit } => write!(
                formatter,
                "the managed server response body exceeded the {limit}-byte buffer limit"
            ),
            Self::UpstreamStatus { status, .. } => {
                write!(formatter, "the managed server returned HTTP {status}")
            }
        }
    }
}

impl Error for BridgeError {}
