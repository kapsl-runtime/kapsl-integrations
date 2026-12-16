//! Reading an upstream response body: raw chunks, deadlines and
//! cancellation, and bounded collection.

use hyper::body::{Bytes, HttpBody};
use hyper::Body;
use std::time::Duration;
use tokio::time::Instant;

use super::{cancelled, BridgeError, ByteStream};
use crate::Cancellation;

pub(super) fn decode_raw_body(
    body: Body,
    total_deadline: Instant,
    first_body: Duration,
    idle_body: Duration,
    cancellation: Option<Cancellation>,
) -> ByteStream {
    Box::pin(futures::stream::try_unfold(
        (body, first_body, cancellation),
        move |(mut body, wait, cancellation)| async move {
            next_body_chunk(&mut body, total_deadline, wait, cancellation.as_ref())
                .await
                .map(|chunk| chunk.map(|chunk| (chunk.to_vec(), (body, idle_body, cancellation))))
        },
    ))
}

/// Reads the rest of a body on a task so its HTTP/1 connection can return to
/// the pool. Bounded by the body deadlines; never cancelled by the request.
pub(super) fn spawn_terminal_body_drain(
    mut body: Body,
    total_deadline: Instant,
    idle_body: Duration,
) {
    tokio::spawn(async move {
        while let Ok(Some(_)) = next_body_chunk(&mut body, total_deadline, idle_body, None).await {}
    });
}

pub(super) fn check_stream_control(
    total_deadline: Instant,
    cancellation: Option<&Cancellation>,
) -> Result<(), BridgeError> {
    if cancellation.is_some_and(Cancellation::is_cancelled) {
        return Err(BridgeError::Cancelled);
    }
    if Instant::now() >= total_deadline {
        return Err(BridgeError::TotalTimeout);
    }
    Ok(())
}

pub(super) async fn next_body_chunk(
    body: &mut Body,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<&Cancellation>,
) -> Result<Option<Bytes>, BridgeError> {
    check_stream_control(total_deadline, cancellation)?;
    let idle_deadline = (Instant::now() + idle_body).min(total_deadline);
    tokio::select! {
        result = body.data() => {
            result
                .transpose()
                .map_err(|error| BridgeError::Body(error.to_string()))
        }
        _ = tokio::time::sleep_until(idle_deadline) => {
            if Instant::now() >= total_deadline {
                Err(BridgeError::TotalTimeout)
            } else {
                Err(BridgeError::IdleBodyTimeout)
            }
        }
        _ = cancelled(cancellation) => Err(BridgeError::Cancelled),
    }
}

pub(super) async fn collect_body_bounded(
    mut body: Body,
    limit: usize,
    total_deadline: Instant,
    idle_body: Duration,
    cancellation: Option<Cancellation>,
) -> Result<Vec<u8>, BridgeError> {
    let mut output = Vec::new();
    while let Some(chunk) =
        next_body_chunk(&mut body, total_deadline, idle_body, cancellation.as_ref()).await?
    {
        let length = output
            .len()
            .checked_add(chunk.len())
            .ok_or(BridgeError::ResponseBodyExceeded { limit })?;
        if length > limit {
            return Err(BridgeError::ResponseBodyExceeded { limit });
        }
        output.extend_from_slice(&chunk);
    }
    Ok(output)
}
