//! The vLLM pack's entrypoint: `kapsl-vllm-adapter --kapsl-managed-protocol=1`.
//! The engine starts it in the replica's private directory, speaks
//! `kapsl-managed-v1` on stdin and stdout, and reads its log on stderr.

use std::process::ExitCode;

use kapsl_vllm_adapter::backend::VllmBackend;

fn main() -> ExitCode {
    match VllmBackend::from_environment() {
        Ok(backend) => kapsl_managed_adapter::run(backend),
        Err(error) => {
            eprintln!("vLLM adapter: {error}");
            ExitCode::FAILURE
        }
    }
}
