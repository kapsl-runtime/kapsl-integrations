//! Provisional KV grants: the memory the engine sets aside for a server's KV
//! pool before the server starts.
//!
//! An adapter asks over the KV control socket of its [`KvConnection`] (KV
//! ABI 1.7) and starts the server with exactly the size it was granted. The
//! server's Kapsl plugin presents the grant's proof when it registers.

use std::collections::BTreeSet;

use kapsl_kv_abi::{
    KvContractError, KvControlRequest, KvControlResponse, KvMemoryDomain, KvProvisionalCandidate,
    KvProvisionalGrant, KvProvisionalGrantRequest,
};

use crate::kapsl_managed_abi::{ErrorCode, Failure};
use crate::kv::KvConnection;

/// The engine's provisional KV grants, as a backend asks for them. The calls
/// block; make them from a blocking task.
pub trait KvGrants: Send + Sync + 'static {
    /// How many blocks of `bytes_per_block` the sizes of an elastic pool in
    /// `domains` must be a multiple of.
    fn alignment_blocks(
        &self,
        connection: &KvConnection,
        domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, Failure>;

    /// Reserves the first candidate of `request` that fits.
    fn reserve(
        &self,
        connection: &KvConnection,
        request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, Failure>;

    /// Gives back what was reserved for `connection`'s participants and no
    /// server has claimed.
    fn cancel(&self, connection: &KvConnection);
}

/// The candidate of `request` that `grant` selected.
pub fn selected_candidate<'a>(
    request: &'a KvProvisionalGrantRequest,
    grant: &KvProvisionalGrant,
) -> Result<&'a KvProvisionalCandidate, Failure> {
    usize::try_from(grant.selected_candidate_index)
        .ok()
        .and_then(|index| request.candidates.get(index))
        .ok_or_else(|| {
            crate::failure(
                ErrorCode::BackendError,
                format!(
                    "the engine granted KV candidate {} of {}",
                    grant.selected_candidate_index,
                    request.candidates.len()
                ),
            )
        })
}

/// [`KvGrants`] over the engine's KV control socket.
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineKvGrants;

impl KvGrants for EngineKvGrants {
    fn alignment_blocks(
        &self,
        connection: &KvConnection,
        domains: &BTreeSet<KvMemoryDomain>,
        bytes_per_block: u64,
    ) -> Result<u64, Failure> {
        let request = KvControlRequest::LiveResizeAlignment {
            memory_domains: domains.clone(),
            bytes_per_block,
        };
        match call(connection, request)? {
            KvControlResponse::LiveResizeAlignment { block_count } if block_count > 0 => {
                Ok(block_count)
            }
            other => Err(unexpected(&other)),
        }
    }

    fn reserve(
        &self,
        connection: &KvConnection,
        request: &KvProvisionalGrantRequest,
    ) -> Result<KvProvisionalGrant, Failure> {
        let request = KvControlRequest::ReserveProvisional {
            request: request.clone(),
        };
        match call(connection, request)? {
            KvControlResponse::ProvisionalGrant { grant } => {
                grant.validate().map_err(contract_failure)?;
                Ok(grant)
            }
            other => Err(unexpected(&other)),
        }
    }

    fn cancel(&self, connection: &KvConnection) {
        let request = KvControlRequest::CancelProvisional {
            participant_base: connection.participant_base.clone(),
        };
        // The engine also drops the grant when it stops the adapter, and
        // when the grant expires.
        if let Err(error) = call(connection, request) {
            eprintln!(
                "could not give back the unused KV grant of {}: {}",
                connection.participant_base, error.message
            );
        }
    }
}

fn unexpected(response: &KvControlResponse) -> Failure {
    crate::failure(
        ErrorCode::BackendError,
        format!("the engine's KV control socket sent another answer than asked for: {response:?}"),
    )
}

/// What a refusal of the engine means for the load that asked.
fn contract_failure(error: KvContractError) -> Failure {
    let code = match &error {
        KvContractError::CapacityExhausted { .. } => ErrorCode::ResourceExhausted,
        KvContractError::Unsupported { .. } | KvContractError::VersionMismatch { .. } => {
            ErrorCode::Unsupported
        }
        _ => ErrorCode::BackendError,
    };
    crate::failure(code, format!("the engine granted no KV memory: {error}"))
}

#[cfg(not(unix))]
fn call(_: &KvConnection, _: KvControlRequest) -> Result<KvControlResponse, Failure> {
    Err(crate::failure(
        ErrorCode::Unsupported,
        "the engine's KV control socket needs a Unix host",
    ))
}

/// One request on a connection of its own.
#[cfg(unix)]
fn call(
    connection: &KvConnection,
    request: KvControlRequest,
) -> Result<KvControlResponse, Failure> {
    let endpoint = &connection.control_endpoint;
    match exchange(endpoint, request) {
        Ok(KvControlResponse::Error { error }) => Err(contract_failure(error)),
        Ok(response) => Ok(response),
        Err(error) => Err(crate::failure(
            ErrorCode::BackendError,
            format!("KV control socket {endpoint}: {error}"),
        )),
    }
}

#[cfg(unix)]
fn exchange(endpoint: &str, request: KvControlRequest) -> Result<KvControlResponse, String> {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::net::UnixStream;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::Duration;

    use kapsl_kv_abi::{
        KvControlRequestEnvelope, KvControlResponseEnvelope, KV_PROVISIONAL_GRANT_ABI_VERSION,
    };

    /// The engine answers from what it has in memory.
    const TIMEOUT: Duration = Duration::from_secs(30);
    const MAX_ANSWER_BYTES: u64 = 1024 * 1024;
    static NEXT_REQUEST: AtomicU64 = AtomicU64::new(1);

    let path = endpoint
        .strip_prefix("unix://")
        .filter(|path| path.starts_with('/'))
        .ok_or("expected an absolute unix:/// socket URL")?;
    let request_id = format!("grant-{}", NEXT_REQUEST.fetch_add(1, Ordering::Relaxed));
    let mut frame = serde_json::to_vec(&KvControlRequestEnvelope {
        abi_version: KV_PROVISIONAL_GRANT_ABI_VERSION,
        request_id: request_id.clone(),
        request,
    })
    .map_err(|error| format!("encode the request: {error}"))?;
    frame.push(b'\n');

    let mut stream = UnixStream::connect(path).map_err(|error| format!("connect: {error}"))?;
    stream
        .set_read_timeout(Some(TIMEOUT))
        .and_then(|()| stream.set_write_timeout(Some(TIMEOUT)))
        .map_err(|error| format!("set a timeout: {error}"))?;
    stream
        .write_all(&frame)
        .map_err(|error| format!("send the request: {error}"))?;
    let mut answer = Vec::new();
    BufReader::new(stream.take(MAX_ANSWER_BYTES))
        .read_until(b'\n', &mut answer)
        .map_err(|error| format!("read the answer: {error}"))?;
    if answer.pop() != Some(b'\n') {
        return Err("the engine closed the connection before its answer was complete".to_string());
    }
    let answer: KvControlResponseEnvelope = serde_json::from_slice(&answer)
        .map_err(|error| format!("the answer cannot be read: {error}"))?;
    if answer.request_id != request_id {
        return Err(format!(
            "the answer is for request '{}', not '{request_id}'",
            answer.request_id
        ));
    }
    Ok(answer.response)
}

#[cfg(all(test, unix))]
mod tests;
