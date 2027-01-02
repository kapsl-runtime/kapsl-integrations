//! GGUF inference through the tensor-based native backend ABI v1.

mod adapter;
mod cancellation;
#[cfg(feature = "device-identity")]
mod devices;
mod ffi;
mod logger;
#[cfg(kapsl_llama_external_pool_sdk)]
mod shared_pool;

pub use adapter::kapsl_backend_v1;

#[cfg(kapsl_llama_external_pool_sdk)]
#[no_mangle]
pub static KAPSL_LLAMA_CPP_KV_MODE_V1: [u8; b"KAPSL_LLAMA_CPP_KV_MODE=shared_pool\0".len()] =
    *b"KAPSL_LLAMA_CPP_KV_MODE=shared_pool\0";

#[cfg(not(kapsl_llama_external_pool_sdk))]
#[no_mangle]
pub static KAPSL_LLAMA_CPP_KV_MODE_V1: [u8; b"KAPSL_LLAMA_CPP_KV_MODE=native\0".len()] =
    *b"KAPSL_LLAMA_CPP_KV_MODE=native\0";
