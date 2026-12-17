//! Kapsl's managed SGLang adapter. The engine starts `kapsl-sglang-managed`
//! as a `kapsl-managed-v1` child process; it starts SGLang through the
//! `kapsl_sglang_adapter.launch` launcher of the pack's Python and forwards
//! requests to SGLang's OpenAI server. Named apart from the Python
//! distribution `kapsl-sglang-adapter`, which runs inside SGLang.

pub mod backend;
pub mod environment;
pub mod launch;
pub mod memory;
pub mod settings;
pub mod shared_pool;
