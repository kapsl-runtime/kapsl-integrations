//! The SGLang pack's entrypoint: `kapsl-sglang-managed --kapsl-managed-protocol=1`.
//! The engine starts it in the replica's private directory, speaks
//! `kapsl-managed-v1` on stdin and stdout, and reads its log on stderr.

use std::process::ExitCode;

use kapsl_sglang_managed::backend::SglangBackend;

fn main() -> ExitCode {
    match SglangBackend::from_environment() {
        Ok(backend) => kapsl_managed_adapter::run(backend),
        Err(error) => {
            eprintln!("SGLang adapter: {error}");
            ExitCode::FAILURE
        }
    }
}
