//! Kapsl's managed vLLM adapter: it finds the pack's Python, plans vLLM's
//! memory with the connector's planner, starts vLLM inside the admitted
//! memory and serves the engine's requests through it, all behind
//! `kapsl-managed-v1`. The KV connector inside vLLM stays as it is.

pub mod backend;
pub mod environment;
pub mod launch;
pub mod memory;
pub mod planner;
pub mod settings;
