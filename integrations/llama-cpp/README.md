# Kapsl llama.cpp adapter

The pack exports the tensor-based `kapsl_backend_v1` C function table. The CPU
profile routes `generate` to `GgufBackend` and `embed`, `rerank` and `classify`
to `GgufPooledBackend`. Each profile publishes its tasks through `describe`.
The ABI owns output buffers until their matching release. Stream callbacks
borrow each result for the duration of the call.

## Profiles

| Cargo feature | Profile | Tasks | KV storage |
| --- | --- | --- | --- |
| `cpu` (default) | `cpu` | Generate, embed, rerank, classify | Native |
| `cuda12` | `cuda12` | Generate | Native |
| `cuda12-shared-pool` | `cuda12` | Generate | Host-owned pool |

A batch accepts up to 32 requests, runs them together and returns results in
input order. An error in one member ends the batch.
Generation streams backend chunks, and a pooled task produces one result.
Cancellation accepts an engine-issued request ID and waits for active work
to drain. A callback that cancels its own request returns to the drain loop.

The shared-pool profile queries `kapsl-kv-native` v1 at initialization and
creates the pool during model loading. It verifies the device, model and replica
owner. llama.cpp's reserve callback names only a sequence slot, so the adapter
records which ABI request holds each slot, from the moment the GGUF scheduler
assigns it until the request's KV use ends. Requests therefore run side by side,
and each reservation carries its own request ID.
Both CUDA variants reject configurations requiring governed device allocation.
The pinned runtime exposes external KV storage, while its CUDA weights and
workspace use the llama.cpp allocator. Release certification requires governed
allocation for those buffers as well.

## Several GPUs

The engine names a GPU by its number in the NVIDIA driver (NVML). CUDA, and
with it llama.cpp, numbers only the GPUs of this process, in an order that
`CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` change. Before a CUDA profile
plans or loads its first model, `src/devices.rs` lists the GPUs with
`kapsl-hal`, as the engine does, and matches them to llama.cpp's devices by PCI
bus id. A GPU that the process cannot see is refused; the model never goes to
another one.

## Dependencies

Only published crates from crates.io are used:

- `kapsl-backend-abi = "=0.2.1"`: the C ABI shared with the engine host;
- `kapsl-kv-abi = "=0.6.4"` for the optional shared pool;
- `kapsl-engine-api = "=0.3.3"`;
- `kapsl-hal = "=0.4.0"` with `nvml` and `kapsl-llama-cpp-2 =
  "=0.1.146-kapsl.5"`, in the CUDA profiles only, to tell several GPUs apart;
- `kapsl-llm = "=0.7.2"` with `gguf`, which provides the GGUF backends for
  generation and for the pooled tasks. Default features stay off: they include
  `gguf-metal`, and the macOS pack is CPU-only;
- `kapsl-llama-cpp-sys-2 = "=0.1.146-kapsl.3"`, Kapsl's llama.cpp fork
  bindings, which carry the external KV pool hooks. It must match the version
  that `kapsl-llm` itself pins.

The ORT adapter pins the same `kapsl-llm` release without `gguf`. Only one
`kapsl-llama-cpp-sys-2` can be in the graph (it links `llama`), so move both
pins together.

llama.cpp is compiled from the sources bundled in `kapsl-llama-cpp-sys-2` by
its build script. Building requires CMake, a C/C++ toolchain, and libclang for
bindgen. CUDA profiles also require the CUDA 12 toolkit.

## Validation

Run the CPU unit tests and the real-library conformance case from the repository root:

```sh
cargo test --locked -p kapsl-backend-llama-cpp
cargo build --locked -p kapsl-backend-llama-cpp -p kapsl-backend-conformance
python3 integrations/llama-cpp/tests/conformance.py --target-dir target/debug
```

The test generates a small deterministic GGUF model locally and runs the kit
against the platform library. CI runs it on Linux x86_64, Linux arm64,
macOS arm64 and Windows x86_64. To exercise native KV extension discovery,
owner validation and reservation callbacks on a host without CUDA, run
`cargo test --locked -p kapsl-backend-llama-cpp --no-default-features --features external-pool-contract`.

The engine's release pipeline owns archive signing and GPU certification.
Issue [#77](https://github.com/kapsl-runtime/kapsl-integrations/issues/77)
tracks publishing the release manifests.
