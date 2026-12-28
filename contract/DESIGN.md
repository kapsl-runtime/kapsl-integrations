# Backend contract v1: design and the 0.3.3 plan

Status: approved on 2026-12-10. Implementation has started; nothing in this
document is released yet.

## Goal

Any inference backend plugs into Kapsl by implementing one contract, published
from this repository. The engine names no backend. Adding a backend means
writing an adapter here and publishing it as a signed pack; the engine does not
change.

Today that is true for ONNX Runtime only. The engine has its own code for
llama.cpp, vLLM and SGLang: their command lines, settings, environment checks,
memory sizing, selection rules and metrics. 0.3.3 moves all of it behind the
contract.

## What a backend provides

A backend is a signed pack. It provides four things.

### 1. A manifest

The signed pack index entry says what the pack is and what it can serve. The
engine chooses a pack from these fields alone:

| Field | Meaning |
|---|---|
| `backend`, `profile`, `pack_version` | Identity. `backend` is an opaque id such as `vllm`; the engine never compares it with a name it knows. |
| `platform`, `architecture`, `accelerator_profile`, `accelerator_requirements`, `minimum_cuda`, `minimum_driver` | Where it runs. |
| `execution_mode` | `native` (a library loaded into the engine) or `managed` (a child process speaking `kapsl-managed-v1`). See [Transports](#2-the-methods-on-one-of-two-transports). The 0.3.2 index wrote `external` for vLLM and SGLang; 0.3.3 packs write `managed`, the value the managed descriptor already requires. |
| `entrypoint` | The library or executable the engine starts. |
| `formats`, `model_types`, `tasks` | What it serves, for example `safetensors` / `causal-lm` / `generate`. |
| `capabilities` | Batching, streaming, cancellation, memory reporting, governed or scoped device allocation, KV participation, concurrent inference. |
| `kv_mode`, `memory_behavior`, `memory` | How it uses KV memory and how its memory is sized before download and load. |
| `compatible_kapsl`, `runtime_abi`, `adapter_abi` | Which engines and contract versions it works with. |
| `priority` | Rank for automatic selection. The highest compatible pack wins; two compatible packs with the same rank are an error, so the choice never depends on engine code. |

New in 0.3.3:

| Field | Meaning |
|---|---|
| `aliases` | Other ids that name this backend, for example `llama_cpp` for `llama-cpp`, so existing model packages keep loading. |
| `limits` | `tensor_parallel` and `replicas`: the largest values the pack supports. Replaces per-backend topology rules in the engine. |
| `settings_schema` | JSON Schema for the pack's settings. The engine checks `metadata.serving.<backend>` plus operator overrides against it before it starts the backend, then passes them to the adapter, which checks them again. |

Today this schema is private to the engine (`BackendPackManifest` in
`kapsl-engine/kapsl-runtime/crates/kapsl-backend-host/src/manager/manifest.rs`)
while the packaging scripts that produce it live here. 0.3.3 publishes it as
part of the contract, with a JSON Schema, so producer and consumer check the
same definition.

### 2. The methods, on one of two transports

Every backend implements the same methods, whichever way it runs:

| Method | Required | Purpose |
|---|---|---|
| `describe` | yes | Report identity, formats, tasks, capabilities and implemented methods. The engine checks them against the signed manifest. |
| `initialize` | yes | Bind devices, the model manifest and the pack settings. No model memory yet. |
| `planned_memory` | yes | Memory the model will need, before anything is allocated. |
| `planned_request_memory` | yes | Memory one request will need. |
| `load` | yes | Load the model inside the memory the engine admitted. |
| `infer` | yes | One request. |
| `infer_batch` | if `batching` | Several requests. |
| `infer_stream` | if `streaming` | A streamed request (requires `cancel`). |
| `cancel` | if `cancellation` | Stop requests and confirm they are quiet. |
| `actual_memory`, `metrics`, `model_info`, `batching_policy` | yes | Reports. |
| `kv_capabilities`, `kv_topology` | if KV participation | KV reports. |
| `memory_demand`, `resize_memory` | if `elastic_memory` (managed only) | Give memory of a loaded model back and take it again. Added after 0.3.3. |
| `health` | yes | Liveness. |
| `unload`, `shutdown` | yes | Release everything and confirm it. |

The lifecycle is the same on both transports:

```text
start → describe → initialize → planned_memory → (engine admits) → load → inference
                                                                   ↑          │
                                                                   └─ unload ─┘
                                       any state → shutdown → stop
```

The two transports already exist as published crates in kapsl-sdk:

| Transport | Crate | Used by today |
|---|---|---|
| native: C function table `kapsl_backend_v1`, loaded into the engine | `kapsl-backend-abi` 0.2.1 (`KapslBackendApiV1`) | ONNX Runtime |
| managed: child process speaking `kapsl-managed-v1` (JSON lines on stdin/stdout, started with `--kapsl-managed-protocol=1`) | `kapsl-managed-abi` 0.1.1 | nothing yet |

The native transport suits libraries that need direct tensor views and the
engine's device allocator (ONNX Runtime, llama.cpp). The managed transport
suits Python servers (vLLM, SGLang): the adapter owns finding Python, building
the backend's command line, translating settings and running the server; the
engine owns the process group, deadlines, restarts and memory admission.

In 0.3.3 every request and streamed token of a managed backend goes through
the adapter, as `kapsl-managed-v1` specifies. Its cost is measured on a GPU
against the 0.3.2 direct HTTP path before release. Only if it costs throughput
does the contract gain an optional capability where the adapter announces a
local endpoint and the engine sends request traffic there, with lifecycle,
memory and health staying on the protocol.

### 3. KV participation (optional)

A backend that shares the engine's KV memory registers as a KV participant
through `kapsl-kv-abi` (control protocol, both transports). An in-process
backend that maps the engine's KV pool directly uses the `kapsl-kv-native`
host extension. Both exist and are published. Elastic KV is turned on per model
with `metadata.serving.kv.live_resize`, whatever the backend.

### 4. Conformance

A pack is accepted when it passes the conformance kit in this repository: the
kit loads the real pack the way the engine does and calls every method it
advertises, including failures, cancellation and cleanup. Two fake packs (one
native, one managed) prove the engine is neutral: an engine binary that has
never heard of them must install, select, load, run and unload them.

## How the engine chooses a pack

The order is the same as in 0.3.2; the values become pack ids.

1. The load request: `kapsl run --serving-backend <id|auto>`, or
   `serving_backend` in `POST /api/models/start`.
2. The model package: `metadata.serving.backend`.
3. Otherwise `auto`.

`auto` keeps the packs whose `formats`, `model_types` and `tasks` include the
model's, that run on this platform and accelerator, and whose
`compatible_kapsl` matches this engine. It ranks them by `priority`, then by
fit. A named id is matched against each pack's `backend` and `aliases`.

`metadata.serving.backend_pack`, which pinned an ONNX pack in 0.3.2, is read as
the same pin as `backend`; a package that names two different packs is
refused.

## Where each backend stands

| Backend | Transport today | What changes |
|---|---|---|
| ONNX Runtime | native, `kapsl_backend_v1` | Nothing but conformance and the published manifest. Its provider settings become pack settings. |
| llama.cpp | native, `kapsl_backend_v1`; the shared KV pool through `kapsl-kv-native` (#82). Until then the older llama-only table `kapsl_llama_cpp_backend_v1` (JSON requests, shared KV through llama-only host callbacks, no `describe` or `infer_batch`) | Done. A CUDA pack still has its weights and workspace placed by llama.cpp's own allocator, so it cannot claim governed device allocation yet. |
| vLLM | none: the engine launches `vllm.entrypoints.openai.api_server` itself, calls the connector's planner, and proxies HTTP | A managed adapter in `integrations/vllm`: planning becomes `planned_memory`, launch becomes `load`, the HTTP proxy becomes `infer` / `infer_stream`. The KV connector inside vLLM stays as it is. |
| SGLang | none: the engine launches `kapsl_sglang_adapter.launch` with SGLang flags and sizes its KV pool from `config.json` | A managed adapter in `integrations/sglang`, with the sizing moved into `planned_memory`. |

## Engine work

engine-core reaches backends through two ports and never names a backend:

- `PackCatalog`: `candidates(contract, target)` and `ensure(selection)`.
  Implemented by `SignedPackCatalog` (today's signed pack manager).
- `PackHost`: `create_engine`, `install_kv`, `kv_trim_candidates`, `trim_kv`,
  `shutdown_model`, `shutdown_all`. Implemented by `NativeHost` in
  kapsl-backend-host and `ManagedHost` in kapsl-managed-host (today's
  kapsl-managed-servers, renamed). The load plan's execution mode picks one.

Selection is done by a `BackendSelector` that compares the model's
`ModelContract` (format, model type and task, replacing kapsl-core's
`EngineKind`) with pack manifests and returns a `BackendDecision`: what was
requested, where the request came from (request, package or auto), the selected
pack and why.

The managed host starts the adapter as a process group, talks
`kapsl-managed-v1` to it, and supervises it: on a crash it kills the group,
retires the adapter's KV participant, waits until the memory is free and starts
again with a fresh admission.

Replicas, scheduling, memory admission, reclaim and the APIs do not change.
They see only the `Engine` trait.

**Memory from the HAL up.** Budget and backing are separate. `MemoryAuthority`
keeps the ledgers and admits loads and KV leases; it holds no pointers. One
`GpuDevicePool` per GPU owns the physical regions that kapsl-hal creates
(arena, IPC and VMM regions behind the `GpuRegion` trait) and hands out leases
on them. Moving memory into the pool is not a second budget charge, and a
region is freed only after everything reading it has let go. A native pack's
device memory is a range of the shared arena, reached through the host's
`allocate_device` callback; its KV pool is an elastic VMM region, reached
through `kapsl-kv-native`. A managed backend's shared KV is an exported region
sent over the KV control socket; its own weights and workspace are charged to
the budget from its report and never backed. In 0.3.3 the pack decides whether
a model uses the device pool: the manifest's `governed_device_allocator` says
whether it can, and its planned memory report (allocations marked
`runtime-managed`) says whether this model will. Pool owners, quotas and metric
labels are keyed by pack id instead of a backend family.

The backend-specific engine code is deleted: the closed backend enums, the
per-backend strategies, the vLLM and SGLang command lines and planners, the
Python checks, `--onnx-*` and the ONNX-only selection route, the llama-only
pack loader, backend-named metrics and KV coordinator methods. Their
replacements are listed in the design review.

## Decisions

1. **Where the contract lives.** The normative contract document, the manifest
   schema and the conformance kit live here. The type crates
   (`kapsl-backend-abi`, `kapsl-managed-abi`, `kapsl-kv-abi`) stay in kapsl-sdk,
   pinned by exact version. One place to read, no cross-repository cycle.
2. **Request traffic for managed backends.** As published: through the adapter.
   Measured on a GPU against 0.3.2's direct path; the direct-endpoint
   capability is added only if the measurement calls for it.
3. **Compatibility with 0.3.2 packs.** None. Packs carry an exact
   `compatible_kapsl` pin, so 0.3.3 publishes new packs.
4. **Crate name.** kapsl-managed-servers becomes kapsl-managed-host.
5. **Backend options.** The `--onnx-*` flags and the ONNX provider fields of
   `hardware_requirements` become pack settings. Operators override any pack
   setting with one generic option, checked by the pack's settings schema.
6. **Elastic KV switch.** `metadata.serving.kv.live_resize`. The 0.3.2 keys
   under a backend's name are read for one release, with a warning. Where a
   package does not set it, the backend chooses: vLLM is elastic on one GPU,
   and SGLang is for a model whose longest request fits in half of its pool.
7. **A safetensors model that names no backend** is served by `auto`, which
   gives vLLM on a CUDA host. 0.3.2 refused it.
8. **`metadata.serving.backend_pack`** is folded into `backend`.
9. **Backend names in existing model packages** are resolved through the
   packs' `aliases`.

## Order of work

1. Contract document and manifest schema (this repository).
2. Conformance kit with the fake native and managed packs.
3. Engine: the two ports, manifest-driven selection and the managed host,
   proven with the fakes.
4. Adapters: llama.cpp onto `kapsl_backend_v1`; vLLM and SGLang as managed
   adapters; every pack's manifest gains the new fields.
5. Engine: delete the backend-specific code.
6. Tests on every platform, one GPU run (including the managed-traffic
   measurement), then 0.3.3.

## Managed packs in a container (0.3.4)

Tracking issue: kapsl-runtime/kapsl-engine#472. A managed pack may run its
entrypoint inside a container image. The contract text is "Running in a
container" in [CONTRACT.md](CONTRACT.md).

Why the engine runs the container itself: a pack whose entrypoint wraps
`docker run -i` gets the protocol through, but the process group the engine
stops holds only the docker client. A backend that outlives the grace period
keeps running in its container, with its GPU memory, while the engine counts
that memory as free.

Decisions (confirmed 2026-12-15):

1. The signed manifest pins the image by digest. The engine never runs an image
   by tag.
2. The engine starts and stops the container. A stop is proven when the
   container no longer exists, never when only a client process is gone.
3. Linux only, with Docker. Docker Desktop on Windows and macOS runs containers
   in a VM, where GPU memory handles cannot be passed.
4. **Out of scope: attaching to a backend server that something else started.**
   The engine could neither admit that server's memory before it was allocated
   nor prove it was freed, so memory admission, reclaim and restarts would rest
   on numbers the engine cannot check.

Manifest shape: `container` names only the image (`image`, `image_bytes`,
`shm_bytes`). The entrypoint stays a signed file of the pack, run inside the
image with the installed pack mounted at its host path. The adapter's code is
then covered by the pack's checksums and the backend's userland by the image
digest, and a pack can use an upstream backend image unchanged instead of a
Kapsl build of it.

Not in the first version:

- KV participation from a container. The pool's segments reach a participant
  as file descriptors over a Unix socket, and CUDA has to import those handles
  inside the container. That needs a GPU check first (engine #477).
- A network for the container. The protocol needs none, and packs work offline.
