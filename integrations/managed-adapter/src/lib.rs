//! The `kapsl-managed-v1` side of a managed backend adapter.
//!
//! An adapter implements [`Backend`] and calls [`run`] from `main`. The loop
//! reads commands from stdin and writes responses to stdout. It keeps the
//! protocol's rules so a backend never sees a command that breaks them:
//!
//! - the first command binds the process to one owner; commands for another
//!   owner are refused;
//! - a command id is used once;
//! - commands are checked against the lifecycle (`initialize`, `load`,
//!   inference, `unload`, `shutdown`) before the backend is called;
//! - request ids are engine-issued and never reused; `cancel` returns once the
//!   named requests have sent their terminal response; cancelling a finished
//!   request succeeds and an unknown one fails;
//! - stream chunks are numbered from zero and followed by exactly one end
//!   event;
//! - `unload` waits until running inference has finished;
//! - `shutdown`, or the engine closing stdin, cancels running requests and
//!   then shuts the backend down.
//!
//! Every backend method runs on its own task, so the reader stays responsive
//! while a load or an inference is running.

pub mod bridge;
mod cancel;
pub mod child;
pub mod grants;
pub mod kv;
pub mod model;
pub mod openai;
pub mod placement;
pub mod python;
mod server;
mod state;
#[cfg(test)]
mod tests;

use std::future::Future;

pub use cancel::Cancellation;
pub use kapsl_engine_api;
pub use kapsl_managed_abi;
pub use server::{
    pack_profile, run, serve, ServeEnd, StreamSink, PACK_PROFILE_ARGUMENT, PROTOCOL_ARGUMENT,
};

use kapsl_engine_api::{
    EngineMetrics, EngineModelInfo, KvBackendCapabilities, KvTopology, MemoryReport,
};
use kapsl_managed_abi::{
    Admission, BatchingPolicy, Descriptor, ErrorCode, Failure, Initialize, InstanceIdentity,
    Output, Request, ResultItem,
};

/// A failure with the given protocol error code.
pub fn failure(code: ErrorCode, message: impl Into<String>) -> Failure {
    Failure {
        code,
        message: message.into(),
    }
}

/// What one managed backend does. The loop calls a method only in a state
/// where the contract allows it, and only after the command validated.
///
/// Methods for optional capabilities have defaults that answer
/// `unsupported`; a backend that declares the capability in its
/// [`Descriptor`] overrides them.
pub trait Backend: Send + Sync + 'static {
    /// What the pack is. Must agree with its signed manifest.
    fn descriptor(&self) -> Descriptor;

    /// Binds devices, the model package's manifest and the pack settings.
    /// `owner` is the model, replica and instance this process serves; memory
    /// report allocation ids should include it so two replicas never report
    /// the same id by accident. Must not allocate model or device memory.
    fn initialize(
        &self,
        owner: InstanceIdentity,
        config: Initialize,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    /// What loading the model needs. Must not allocate it.
    fn planned_memory(
        &self,
        model_path: String,
    ) -> impl Future<Output = Result<MemoryReport, Failure>> + Send;

    /// What serving one request needs. Must not allocate it.
    fn planned_request_memory(
        &self,
        request: Request,
    ) -> impl Future<Output = Result<MemoryReport, Failure>> + Send;

    /// Loads the model inside the admitted memory.
    fn load(
        &self,
        model_path: String,
        admission: Admission,
    ) -> impl Future<Output = Result<(), Failure>> + Send;

    /// One request. Returns `cancelled` promptly once `cancel` is set.
    fn infer(
        &self,
        request: Request,
        admission: Admission,
        cancel: Cancellation,
    ) -> impl Future<Output = Result<Output, Failure>> + Send;

    /// A batch; results keep the input order and request ids.
    fn infer_batch(
        &self,
        requests: Vec<Request>,
        admission: Admission,
        cancel: Vec<Cancellation>,
    ) -> impl Future<Output = Result<Vec<ResultItem>, Failure>> + Send {
        let _ = (requests, admission, cancel);
        async { Err(unsupported("infer_batch")) }
    }

    /// A streamed request. Chunks go to `sink`; the loop sends the end event
    /// when this returns. Returns `cancelled` promptly once `cancel` is set.
    fn infer_stream(
        &self,
        request: Request,
        admission: Admission,
        sink: StreamSink,
        cancel: Cancellation,
    ) -> impl Future<Output = Result<(), Failure>> + Send {
        let _ = (request, admission, sink, cancel);
        async { Err(unsupported("infer_stream")) }
    }

    fn actual_memory(&self) -> impl Future<Output = Result<MemoryReport, Failure>> + Send;

    fn metrics(&self) -> impl Future<Output = Result<EngineMetrics, Failure>> + Send;

    fn model_info(&self) -> impl Future<Output = Result<EngineModelInfo, Failure>> + Send;

    fn batching_policy(&self) -> BatchingPolicy;

    /// How the backend takes part in the engine's KV memory. Asked only of
    /// a backend that declares `kv_participation`.
    fn kv_capabilities(
        &self,
    ) -> impl Future<Output = Result<KvBackendCapabilities, Failure>> + Send {
        async { Err(unsupported("kv_capabilities")) }
    }

    /// The layout of the loaded model's KV cache. Keep this answer,
    /// "unsupported", for a pool that is opaque to the engine and for a
    /// backend whose KV participant registers the layout itself.
    fn kv_topology(&self) -> impl Future<Output = Result<KvTopology, Failure>> + Send {
        async { Err(unsupported("kv_topology")) }
    }

    /// Whether the backend serves, and why not.
    fn health(&self) -> impl Future<Output = (bool, String)> + Send;

    /// Releases the model's memory. Called after running inference finished.
    fn unload(&self) -> impl Future<Output = Result<(), Failure>> + Send;

    /// Releases everything, including child processes. Called once, in any
    /// state, after running requests were cancelled.
    fn shutdown(&self) -> impl Future<Output = ()> + Send;
}

fn unsupported(method: &str) -> Failure {
    failure(
        ErrorCode::Unsupported,
        format!("this backend does not implement {method}"),
    )
}
