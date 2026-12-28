//! The checks every pack runs, on either transport.
//!
//! Each transport implements [`Pack`] and [`Instance`]; [`run`] drives one
//! instance through the contract's lifecycle in order and out of order.

use std::fmt;
use std::path::Path;

use kapsl_engine_api::{
    BinaryTensorPacket, InferenceRequest, KvBackendCapabilities, KvMetadataMode, KvTopology,
    MemoryDomain, MemoryReport,
};
use serde_json::{Map, Value};

use crate::case::Case;
use crate::manifest::PackManifest;
use crate::report::Report;

/// Contract error kinds (CONTRACT.md section 6), plus `Protocol` for a
/// broken exchange the kit detected itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    InvalidArgument,
    Incompatible,
    Unsupported,
    NotReady,
    ResourceExhausted,
    Cancelled,
    Backend,
    Panic,
    Protocol,
}

#[derive(Debug, Clone)]
pub struct CallError {
    pub kind: Kind,
    pub message: String,
}

impl CallError {
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    pub fn protocol(message: impl Into<String>) -> Self {
        Self::new(Kind::Protocol, message)
    }
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.kind, self.message)
    }
}

pub type CallResult<T> = Result<T, CallError>;

/// What a stream did.
#[derive(Debug)]
pub struct StreamRun {
    pub chunks: u64,
    /// Ordering, ownership or format problems seen in the chunks.
    pub violations: Vec<String>,
    /// The terminal outcome.
    pub end: CallResult<()>,
    /// The cancel acknowledgement, when the run cancelled after one chunk.
    pub cancel: Option<CallResult<()>>,
    /// Chunks that arrived after the cancel acknowledgement.
    pub chunks_after_cancel: u64,
}

impl StreamRun {
    pub fn failed(error: CallError) -> Self {
        Self {
            chunks: 0,
            violations: Vec::new(),
            end: Err(error),
            cancel: None,
            chunks_after_cancel: 0,
        }
    }
}

/// A started backend instance (native: an initialized handle; managed: a
/// running, initialized adapter process).
pub trait Instance {
    fn planned_memory(&mut self, model: &Path) -> CallResult<MemoryReport>;
    /// `grant` is the memory the engine admitted (managed transport only).
    fn load(&mut self, model: &Path, grant: &MemoryReport) -> CallResult<()>;
    fn request_memory(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<MemoryReport>;
    fn infer(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
    ) -> CallResult<BinaryTensorPacket>;
    fn infer_concurrent(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> Vec<CallResult<BinaryTensorPacket>>;
    fn infer_batch(
        &mut self,
        requests: &[(u64, InferenceRequest)],
    ) -> CallResult<Vec<BinaryTensorPacket>>;
    fn stream(
        &mut self,
        request_id: u64,
        request: &InferenceRequest,
        cancel_after_first_chunk: bool,
    ) -> StreamRun;
    fn cancel(&mut self, request_ids: &[u64]) -> CallResult<()>;
    fn actual_memory(&mut self) -> CallResult<MemoryReport>;
    fn metrics(&mut self) -> CallResult<()>;
    fn model_info(&mut self) -> CallResult<()>;
    fn batching_policy(&mut self) -> CallResult<()>;
    /// How the pack takes part in the engine's KV memory. Called only for a
    /// pack that declares `kv_participation`.
    fn kv_capabilities(&mut self) -> CallResult<KvBackendCapabilities>;
    /// The layout of the loaded model's KV cache, `None` when an in-process
    /// pack reports `null`. Called only for a pack that declares
    /// `kv_participation`.
    fn kv_topology(&mut self) -> CallResult<Option<KvTopology>>;
    fn health(&mut self) -> CallResult<()>;
    fn unload(&mut self) -> CallResult<()>;
    /// Checks only one transport has, run while a model is loaded.
    fn transport_checks(&mut self, _report: &mut Report, _ids: &mut Ids, _case: &Case) {}
    fn shutdown(self: Box<Self>) -> Result<String, String>;
}

pub trait Pack {
    /// Start an instance with these pack settings.
    fn start(&self, settings: &Map<String, Value>) -> CallResult<Box<dyn Instance>>;
}

/// Engine-issued request ids: nonzero and never reused.
pub struct Ids(u64);

impl Ids {
    pub fn new() -> Self {
        Self(1000)
    }

    pub fn next(&mut self) -> u64 {
        self.0 += 1;
        self.0
    }
}

/// A setting no pack declares; initialize must refuse it.
pub const UNKNOWN_SETTING: &str = "kapsl_conformance_unknown_setting";

/// The call must fail, and say why.
pub fn expect_error<T>(outcome: CallResult<T>, what: &str) -> Result<String, String> {
    match outcome {
        Ok(_) => Err(format!("{what} succeeded")),
        Err(error) if error.kind == Kind::Protocol => Err(error.to_string()),
        Err(error) if error.message.trim().is_empty() => Err(format!(
            "{what} failed ({:?}) without a message",
            error.kind
        )),
        Err(error) => Ok(error.to_string()),
    }
}

/// Allocation ids are present and unique within their domain.
pub fn validate_report(report: &MemoryReport) -> Result<String, String> {
    let mut seen = std::collections::HashSet::<(&MemoryDomain, &str)>::new();
    for allocation in &report.allocations {
        if allocation.allocation_id.trim().is_empty() {
            return Err("an allocation has no id".into());
        }
        if !seen.insert((&allocation.domain, allocation.allocation_id.as_str())) {
            return Err(format!(
                "allocation id {} repeats in one domain",
                allocation.allocation_id
            ));
        }
    }
    Ok(format!(
        "{} allocation(s), {} bytes",
        report.allocations.len(),
        total_bytes(report)
    ))
}

pub fn total_bytes(report: &MemoryReport) -> usize {
    report
        .allocations
        .iter()
        .map(|allocation| allocation.bytes)
        .sum()
}

fn same_packet(a: &BinaryTensorPacket, b: &BinaryTensorPacket) -> bool {
    a.shape == b.shape && a.dtype == b.dtype && a.data == b.data
}

fn describe_packet(packet: &BinaryTensorPacket) -> String {
    format!(
        "{} {:?}, {} bytes",
        packet.dtype.as_str(),
        packet.shape,
        packet.data.len()
    )
}

pub fn ok<T>(outcome: CallResult<T>) -> Result<T, String> {
    outcome.map_err(|error| error.to_string())
}

/// `outcome` as the answer to the case's `request`.
pub fn expected_output(
    outcome: CallResult<BinaryTensorPacket>,
    case: &Case,
) -> Result<String, String> {
    let output = ok(outcome)?;
    match &case.expect_output {
        Some(expected) if !same_packet(expected, &output) => Err(format!(
            "output is {}, expected {}",
            describe_packet(&output),
            describe_packet(expected)
        )),
        _ => Ok(describe_packet(&output)),
    }
}

/// The verdict on a `kv_topology` answer. "No layout" is the error
/// "unsupported", or the report `null` from an in-process pack; it passes
/// only where CONTRACT.md section 7 allows it.
fn kv_layout_check(
    answer: CallResult<Option<KvTopology>>,
    layout_optional: bool,
) -> Result<String, String> {
    let topology = match answer {
        Ok(topology) => topology,
        Err(error) if error.kind == Kind::Unsupported => None,
        Err(error) => return Err(error.to_string()),
    };
    match topology {
        Some(topology) => {
            topology.validate().map_err(|error| error.to_string())?;
            Ok(format!("{} cache group(s)", topology.cache_groups.len()))
        }
        None if layout_optional => Ok("no layout reported".to_string()),
        None => Err("a pack with a structured pool gave no layout".to_string()),
    }
}

/// Drive the pack through the contract.
pub fn run(pack: &dyn Pack, manifest: &PackManifest, case: &Case, report: &mut Report) {
    let capabilities = &manifest.capabilities;
    let mut ids = Ids::new();

    // Settings the pack does not declare are refused at initialize.
    let mut unknown = case.settings.clone();
    unknown.insert(UNKNOWN_SETTING.into(), Value::Bool(true));
    match pack.start(&unknown) {
        Ok(instance) => {
            let _ = instance.shutdown();
            report.fail(
                "initialize.rejects-unknown-settings",
                format!("initialize accepted the undeclared setting `{UNKNOWN_SETTING}`"),
            );
        }
        Err(error) => {
            report.record(
                "initialize.rejects-unknown-settings",
                expect_error::<()>(Err(error), "initialize"),
            );
        }
    }

    // A failed load leaves an instance that still answers and shuts down.
    if let Some(invalid) = &case.invalid_model {
        match pack.start(&case.settings) {
            Ok(mut instance) => {
                report.record(
                    "load.invalid-model-fails",
                    expect_error(
                        instance.load(invalid, &MemoryReport::default()),
                        "loading a file that is not a model",
                    ),
                );
                report.record(
                    "health.after-failed-load",
                    ok(instance.health()).map(|()| String::new()),
                );
                report.record("shutdown.after-failed-load", instance.shutdown());
            }
            Err(error) => {
                report.fail("initialize", error.to_string());
                return;
            }
        }
    }

    let mut instance = match pack.start(&case.settings) {
        Ok(instance) => {
            report.pass("initialize", "");
            instance
        }
        Err(error) => {
            report.fail("initialize", error.to_string());
            return;
        }
    };

    // Before load: reports answer, inference fails.
    let before = instance.actual_memory();
    let before_bytes = before.as_ref().map(total_bytes).unwrap_or(0);
    report.record(
        "reports.before-load",
        ok(before)
            .and_then(|report| validate_report(&report))
            .and_then(|_| ok(instance.metrics()))
            .and_then(|()| ok(instance.health()))
            .map(|()| "actual memory, metrics and health answer".to_string()),
    );
    report.record(
        "infer.before-load-fails",
        expect_error(
            instance.infer(ids.next(), &case.request),
            "inference before load",
        ),
    );

    // Planning allocates nothing.
    let planned = instance.planned_memory(&case.model);
    let grant = planned.as_ref().cloned().unwrap_or_default();
    report.record(
        "planned-memory",
        ok(planned).and_then(|report| validate_report(&report)),
    );
    report.record(
        "planned-memory.allocates-nothing",
        ok(instance.actual_memory()).and_then(|after| {
            if total_bytes(&after) == before_bytes {
                Ok(String::new())
            } else {
                Err(format!(
                    "live memory went from {before_bytes} to {} bytes",
                    total_bytes(&after)
                ))
            }
        }),
    );

    if !report.record(
        "load",
        ok(instance.load(&case.model, &grant)).map(|()| String::new()),
    ) {
        report.record("shutdown", instance.shutdown());
        return;
    }
    report.record(
        "load.twice-fails",
        expect_error(instance.load(&case.model, &grant), "loading a second time"),
    );
    report.record(
        "reports.loaded",
        ok(instance.actual_memory())
            .and_then(|report| validate_report(&report))
            .and_then(|memory| {
                ok(instance.model_info())?;
                ok(instance.metrics())?;
                ok(instance.batching_policy())?;
                ok(instance.health())?;
                Ok(format!("live memory {memory}"))
            }),
    );
    if capabilities.kv_participation {
        let kv = instance.kv_capabilities();
        // CONTRACT.md section 7: a pack with an opaque pool has no layout to
        // give, and a managed pack's KV participant may register it itself.
        let layout_optional = manifest.is_managed()
            || kv
                .as_ref()
                .is_ok_and(|kv| kv.metadata_mode != KvMetadataMode::Structured);
        report.record(
            "kv.capabilities",
            ok(kv).and_then(|kv| {
                kv.validate().map_err(|error| error.to_string())?;
                Ok(format!("{:?}, {:?} metadata", kv.tier, kv.metadata_mode))
            }),
        );
        report.record(
            "kv.topology",
            kv_layout_check(instance.kv_topology(), layout_optional),
        );
    }
    let estimate_id = ids.next();
    report.record(
        "request-memory",
        ok(instance.request_memory(estimate_id, &case.request))
            .and_then(|report| validate_report(&report)),
    );

    let infer_id = ids.next();
    report.record(
        "infer",
        expected_output(instance.infer(infer_id, &case.request), case),
    );

    if capabilities.concurrent_inference {
        let requests: Vec<(u64, InferenceRequest)> =
            (0..4).map(|_| (ids.next(), case.request.clone())).collect();
        let failures: Vec<String> = instance
            .infer_concurrent(&requests)
            .into_iter()
            .filter_map(|outcome| outcome.err().map(|error| error.to_string()))
            .collect();
        report.record(
            "infer.concurrent",
            if failures.is_empty() {
                Ok("4 overlapping requests".into())
            } else {
                Err(failures.join("; "))
            },
        );
    }

    if capabilities.batching {
        let requests: Vec<(u64, InferenceRequest)> =
            (0..3).map(|_| (ids.next(), case.request.clone())).collect();
        report.record(
            "infer-batch",
            ok(instance.infer_batch(&requests)).and_then(|outputs| {
                if outputs.len() == requests.len() {
                    Ok(format!("{} results in order", outputs.len()))
                } else {
                    Err(format!(
                        "{} results for {} requests",
                        outputs.len(),
                        requests.len()
                    ))
                }
            }),
        );
    }

    if capabilities.streaming {
        let run = instance.stream(ids.next(), &case.request, false);
        report.record(
            "infer-stream",
            match (&run.end, run.violations.is_empty(), run.chunks) {
                (Err(error), _, _) => Err(error.to_string()),
                (Ok(()), false, _) => Err(run.violations.join("; ")),
                (Ok(()), true, 0) => Err("the stream ended without a chunk".into()),
                (Ok(()), true, chunks) => Ok(format!("{chunks} chunk(s) in order")),
            },
        );
    }

    if capabilities.cancellation {
        if capabilities.streaming {
            match &case.stream_request {
                Some(stream_request) => {
                    let run = instance.stream(ids.next(), stream_request, true);
                    report.record("cancel.stream", cancelled_stream(&run));
                }
                None => {
                    report.fail("cancel.stream", "the case has no stream_request to cancel");
                }
            }
        }
        report.record(
            "cancel.finished-succeeds",
            ok(instance.cancel(&[infer_id])).map(|()| String::new()),
        );
        report.record(
            "cancel.unknown-fails",
            expect_error(
                instance.cancel(&[ids.next()]),
                "cancelling a request id that was never used",
            ),
        );
    }

    instance.transport_checks(report, &mut ids, case);

    report.record("unload", ok(instance.unload()).map(|()| String::new()));
    report.record(
        "infer.after-unload-fails",
        expect_error(
            instance.infer(ids.next(), &case.request),
            "inference after unload",
        ),
    );
    report.record(
        "unload.releases-memory",
        ok(instance.actual_memory()).and_then(|after| {
            if total_bytes(&after) <= before_bytes {
                Ok(format!("{} bytes live", total_bytes(&after)))
            } else {
                Err(format!(
                    "{} bytes still live after unload; {before_bytes} before load",
                    total_bytes(&after)
                ))
            }
        }),
    );

    report.record(
        "reload",
        ok(instance.load(&case.model, &grant))
            .and_then(|()| ok(instance.infer(ids.next(), &case.request)))
            .and_then(|_| ok(instance.unload()))
            .map(|()| "load, infer and unload again".into()),
    );

    report.record("shutdown", instance.shutdown());
}

fn cancelled_stream(run: &StreamRun) -> Result<String, String> {
    match &run.cancel {
        None => return Err("the stream ended before a chunk could be cancelled".into()),
        Some(Err(error)) => return Err(format!("cancel failed: {error}")),
        Some(Ok(())) => {}
    }
    if !run.violations.is_empty() {
        return Err(run.violations.join("; "));
    }
    if run.chunks_after_cancel > 0 {
        return Err(format!(
            "{} chunk(s) arrived after cancel returned",
            run.chunks_after_cancel
        ));
    }
    match &run.end {
        Err(error) if error.kind == Kind::Cancelled => {
            Ok(format!("stopped after {} chunk(s)", run.chunks))
        }
        Err(error) => Err(format!("the stream ended with {error}, not as cancelled")),
        Ok(()) => Err(format!(
            "the stream ran to completion ({} chunks) after cancel",
            run.chunks
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn topology(cache_groups: Value) -> KvTopology {
        serde_json::from_value(json!({
            "abi_version": {"major": 1, "minor": 0},
            "model_fingerprint": "sha256:model",
            "cache_groups": cache_groups,
        }))
        .unwrap()
    }

    fn one_group() -> Value {
        json!([{
            "group_id": "attention",
            "layers": [{"index": 0}],
            "geometry": {
                "kind": "opaque",
                "layout_id": "test",
                "block_size_tokens": null,
                "bytes_per_block": null,
            },
            "policy": {"kind": "full_attention"},
        }])
    }

    #[test]
    fn a_valid_layout_passes_and_an_invalid_one_fails() {
        for layout_optional in [false, true] {
            assert_eq!(
                kv_layout_check(Ok(Some(topology(one_group()))), layout_optional),
                Ok("1 cache group(s)".to_string())
            );
            assert!(kv_layout_check(Ok(Some(topology(json!([])))), layout_optional).is_err());
        }
    }

    #[test]
    fn no_layout_passes_only_where_the_contract_allows_it() {
        let unsupported = || Err(CallError::new(Kind::Unsupported, "no layout"));
        assert!(kv_layout_check(unsupported(), true).is_ok());
        assert!(kv_layout_check(Ok(None), true).is_ok());
        assert!(kv_layout_check(unsupported(), false).is_err());
        assert!(kv_layout_check(Ok(None), false).is_err());
    }

    #[test]
    fn any_other_failure_fails() {
        let failed = kv_layout_check(Err(CallError::new(Kind::Backend, "it broke")), true);
        assert!(failed.unwrap_err().contains("it broke"));
    }
}
