# Kapsl backend contract v1

This document is the contract between the Kapsl engine and an inference
backend. A backend that meets it runs on Kapsl without any change to the
engine. The words *must*, *must not* and *may* are requirements; everything
else explains them.

The wire formats are defined by three published crates in
[kapsl-sdk](https://github.com/kapsl-runtime/kapsl-sdk). This document says
what every backend must do on top of them, whichever one it uses.

| Part | Defined by |
|---|---|
| Native transport, C function table `kapsl_backend_v1` | `kapsl-backend-abi` 0.2 ([README](https://github.com/kapsl-runtime/kapsl-sdk/blob/main/crates/contracts/kapsl-backend-abi/README.md), `include/kapsl_backend_v1.h`) |
| Managed transport, `kapsl-managed-v1` over a child process's stdin and stdout | `kapsl-managed-abi` 0.2 ([README](https://github.com/kapsl-runtime/kapsl-sdk/blob/main/crates/contracts/kapsl-managed-abi/README.md)) |
| KV participation and the `kapsl-kv-native` host extension | `kapsl-kv-abi` 0.6 ([README](https://github.com/kapsl-runtime/kapsl-sdk/blob/main/crates/contracts/kapsl-kv-abi/README.md)) |
| Tensor requests, results and reports | `kapsl-engine-api` 0.3 (JSON representations) |
| The pack manifest | [`schema/backend-pack.v1.json`](schema/backend-pack.v1.json) in this directory |

## 1. A backend is a signed pack

A backend ships as a pack: an archive with the backend's entrypoint and
everything it needs to run offline. The pack's entry in the signed pack index
(its manifest) tells the engine what the pack is, where it runs and what it can
serve. The engine selects, downloads, verifies and starts packs from these
entries alone.

- A pack *must* be self-contained. Starting it *must not* download code or
  mutable dependencies.
- The manifest *must* validate against the schema. The engine refuses an entry
  that does not.
- `execution_mode` names the transport: `native` for a library loaded into the
  engine's process, `managed` for an executable the engine starts as a child
  process or, with `container`, inside a container (see "Running in a
  container").
- `backend` is the pack's id. It is opaque: the engine compares it with the id
  a user or model package names, never with a name built into the engine. An
  id is 1 to 128 characters of `a-z`, `0-9`, `-`, `_` and `.`, starting with a
  letter or digit. `aliases` lists other ids that name the same backend, with
  the same rules.
- `compatible_kapsl` is a semver requirement on the engine version. Packs are
  built and signed for the engine releases they name.

### How the engine chooses a pack

1. If the load request names a backend (`kapsl run --serving-backend <id>`, or
   `serving_backend` in `POST /api/models/start`), that id is used.
2. Otherwise, if the model package names one (`metadata.serving.backend`),
   that id is used.
3. Otherwise, or if the named value is `auto`, the engine chooses.

A named id selects the packs whose `backend` or `aliases` contain it. Then,
named or not, the engine keeps only the packs that:

- list the model's format, model type and task in `formats`, `model_types` and
  `tasks`;
- run on this platform, architecture and accelerator, including
  `minimum_cuda` and `minimum_driver`;
- have a `compatible_kapsl` that matches this engine;
- have the capabilities the deployment requires (for example `streaming` for
  a streamed API, or a governed device allocator where the operator demands
  one).

Among those, the highest `priority` wins. Two remaining packs with the same
`priority` and version are an error: the operator must name one. If nothing
remains, the load fails and the error lists each rejected pack and why. The
engine never substitutes another backend for a named one.

### Running in a container

From Kapsl 0.3.4, a managed pack may run its entrypoint inside a container
image, for a backend whose userland (CUDA libraries, Python, the server itself)
is easier to ship as an image. The manifest's `container` object names the
image. The transport, the methods and every rule below stay the same. Earlier
engines refuse a manifest with `container`.

- `container.image` *must* pin the image by digest
  (`repository@sha256:<digest>`). The engine never runs an image by tag.
  Installing the pack pulls the image by that digest; starting it never pulls.
- The entrypoint is still a file of the signed pack, with its checksum in
  `files`. The engine runs it inside the image, in place of the image's own
  entrypoint and command, with the same arguments it gives a child process.
  It *must* run in the image's userland.
- The installed pack and the model package are mounted read-only, and the
  replica's working directory read-write, at the same paths as on the host.
  Every path the engine sends stays valid. The working directory is the only
  writable path, and `HOME` points at it.
- The container runs as the engine's user and group, with every Linux
  capability dropped and no new privileges, and has no network apart from
  loopback. Like every pack, it *must* work offline.
- A small init is the container's process 1 and starts the entrypoint. The
  adapter *must not* rely on being process 1.
- The adapter speaks `kapsl-managed-v1` on the container's stdin and stdout.
  Its stderr is the adapter log. Docker keeps no log of the container.
- The container sees only the replica's GPUs, chosen by UUID. Inside, they are
  numbered from 0 in the order of `devices` in initialize, and each
  `device_id` the engine sends is that number.
- The engine starts and stops the container. A stop is proven when the
  container no longer exists; until then its memory counts as in use. The
  adapter's shutdown rules do not change.
- `container.shm_bytes` sizes the container's `/dev/shm` for a backend that
  shares memory between its own processes.
- A container pack may take part in the engine's KV memory
  (`kv_participation`, `kv_mode: shared_pool`). The engine mounts its KV
  control socket into the container, read-only, at the path `kv_connection`
  names, and the memory arrives over it as it does in a process. The
  participant *must* name its memory by the engine's device ids, which are
  not the numbers the container has for its GPUs (section 7).
- Containers are supported on Linux only, with Docker.

## 2. The methods

Every backend implements the same methods on either transport.

| Method | Required | Native table field | Managed command |
|---|---|---|---|
| describe | always | `describe` | `describe` |
| initialize | always | `initialize` | `initialize` |
| planned memory | always | `planned_memory` | `planned_memory` |
| planned request memory | always | `planned_request_memory` | `planned_request_memory` |
| load | always | `load_model` | `load` |
| infer | always | `infer` | `infer` |
| infer batch | if `batching` | `infer_batch` | `infer_batch` |
| infer stream | if `streaming` | `infer_stream` | `infer_stream` |
| cancel | if `cancellation` | `cancel` | `cancel` |
| actual memory | always | `actual_memory` | `actual_memory` |
| metrics | always | `metrics` | `metrics` |
| model info | always | `model_info` | `model_info` |
| batching policy | always | `batching_policy` | `batching_policy` |
| KV capabilities, KV topology | if `kv_participation` | `kv_capabilities`, `kv_topology` | `kv_capabilities`, `kv_topology` |
| memory demand, resize memory | if `elastic_memory` (managed only) | none | `memory_demand`, `resize_memory` |
| health | always | `health_check` | `health` |
| unload | always | `unload` | `unload` |
| shutdown | always | `shutdown` | `shutdown` |

- A backend *must* implement every method marked "always", and *must*
  implement an optional method exactly when it declares the capability. A
  declared method that answers "unsupported" fails conformance. The one
  exception is `kv_topology` (section 7).
- `streaming` requires `cancellation`.
- `memory_reporting` is required.
- The table is complete for both transports. A method that one transport
  does not have is marked *managed only* or *native only* in the second
  column, and its section says why. The conformance kit's own tests compare
  the table with the native function table and the managed protocol, so a
  method cannot be added to one transport without a row here.

### Lifecycle

```text
start → describe → initialize → planned memory → (engine admits) → load → inference
                                                                     ↑          │
                                                                     └─ unload ─┘
                                        any state → shutdown → stop
```

- **describe** reports identity, formats, model types, tasks, capabilities and
  (managed) the implemented methods. The engine compares every field with the
  signed manifest and refuses the pack if they disagree.
- **initialize** binds the assigned devices, the model package's manifest and
  the pack settings (section 4). It *must not* allocate model or device memory.
- **planned memory** and **planned request memory** estimate what loading the
  model and serving one request will need. They *must not* allocate what they
  estimate.
- **load** loads the model inside the memory the engine admitted. Only load may
  allocate model memory. A successful load means the model serves requests and
  its live memory is reportable.
- **unload** waits for inference, cancellation and device work to finish and
  releases the model's memory before it reports success. The backend may then
  be loaded again. It *may* cancel requests that still run after a bounded
  wait, so that it answers within the engine's unload deadline of 60 seconds:
  the shared managed adapter runtime waits 30 seconds, then cancels them and
  gives them 5 seconds to end.
- **shutdown** is valid in every state, including after a failed initialize or
  load. It releases everything the backend owns, including child processes.
- **health** and the reports work in every state after initialize.

Calling a method in the wrong state *must* fail with a clear error, never
succeed silently. A failure *must never* report memory as released when it is
not.

## 3. Memory

The engine owns memory admission. The backend says what it needs; the engine
decides whether it gets it.

- Planned, live and per-request reports *must* name each allocation, its
  domain (host or device) and its source: `runtime-managed` when the memory
  comes from the engine's host callbacks, `backend-managed` when the backend
  allocates it itself. The engine accounts for them separately and backs only
  runtime-managed allocations from its device pool.
- A backend *must* stay within the admitted amounts. Reporting fewer bytes does
  not free anything: the engine's accounting and the memory it observes are
  authoritative.
- Native: when the manifest declares `governed_device_allocator`, all device
  memory on the certified path *must* come from the host callbacks in
  `KapslBackendHostV1`, and be returned with the same allocation id and
  pointer. Device work *must* be synchronized before unload or shutdown lets
  that memory be reused.
- Native: an accelerator pack without `governed_device_allocator` declares
  `memory_behavior.device_allocation: "backend"`. It allocates its device
  memory itself, *must* report every such allocation as `backend-managed`, and
  is held to the admitted amounts like any other pack.
- Managed: every load and request carries an engine-issued admission grant. The
  adapter *must* refuse work whose grant is missing or does not match, and
  *must not* create, enlarge or transfer grants.

The manifest's `memory` and `memory_behavior` fields describe the backend's
memory before it is downloaded, so the engine can refuse a pack that cannot
fit without fetching it.

### Elastic memory (optional, managed only)

Some memory of a loaded model depends on the work it does, for example the
workspace for a batch. A managed backend that declares `elastic_memory` can give
such memory back, and take it again, while the model serves. It is off unless
the model package turns it on (section 4); `initialize` then carries
`elastic_memory: true`.

- **Off**, the backend plans the most it needs and its memory demand is empty.
- **On**, each elastic allocation has a fixed list of sizes, its *steps*.
  Planned memory *must* name each one at its smallest step, and load *must*
  take no more than that.
- **memory demand** names the loaded model's elastic allocations: their steps,
  the step held now, the smallest step that serves the waiting work, and the
  step the recent work could have used. It is empty when no model is loaded.
- **resize memory** replaces the grant of the loaded model. It fails when no
  model is loaded. The backend answers with the memory it then holds, which
  *must* be inside the new grant.
  - A larger grant is a permission. The backend *may* stay below it, and *must*
    prove that a step fits before work relies on it.
  - For a smaller grant, the backend waits for the device work that uses the
    memory and releases it before it answers. Only then does the engine count
    the memory as free.
  - A backend that cannot follow the grant answers "out of resources". It then
    holds what it held before, under the old grant.
- The engine may send both while inference runs, whatever `concurrent_inference`
  says. Requests that run or wait *must not* fail because of a resize. It sends
  one resize at a time, and none beside load or unload.
- A request that needs a larger step than the one held waits for the engine to
  grant it, and fails with "out of resources" when that takes too long. Requests
  that fit go on meanwhile.
- A model that is unloaded and loaded again starts at its smallest steps.

## 4. Settings

A model package may carry settings for a backend under
`metadata.serving.<backend>`, where `<backend>` is the pack id or one of its
aliases. An operator may override single settings at load time.

- The engine does not read these settings. It merges the operator's overrides
  into the package's settings and passes the result to the backend at
  initialize: `options_json` on the native transport, `options` on the managed
  one.
- The manifest's `settings_schema` is a JSON Schema for them. The engine
  rejects settings that do not validate before starting the backend, and the
  backend *must* reject settings it does not understand rather than ignore
  them.
- A setting *must not* change which memory the engine admitted or which
  devices it assigned. Those come from the engine only.

The engine reads one backend setting, and only when the manifest names it. A
pack that limits how many runs a model has at once declares `concurrent_runs`,
so that the engine can plan memory for them before the model loads:

- `setting` is the setting that sets the number, for example `tuning.sessions`.
- Without that setting, a model has one run for each logical core of the
  machine, but no more than `default_maximum`. The backend *must* use the same
  number.
- `memory.per_run` says that every run has its own copy of the weights and its
  own workspace.

Settings the engine itself acts on are not backend settings. For example,
`metadata.serving.kv.live_resize` turns elastic KV on or off for a backend that
shares the engine's KV memory (section 7), and elastic memory for one that
declares `elastic_memory` (section 3).

## 5. Requests

- A request is identified by an engine-issued id. A backend *must not* reuse,
  invent or reassign request ids.
- Batch results keep the input order and the request ids.
- The engine calls inference concurrently only when the manifest declares
  `concurrent_inference`. Cancellation is callable concurrently in any case.
- A backend that declares `concurrent_inference` *must* also answer its reports
  while inference runs: planned request memory, actual memory, metrics, model
  info, batching policy, and KV capabilities and topology. The engine asks for
  some of them before it sends each request, so a report *must not* wait for a
  running request to end. Engines before 0.3.4 held the reports of a native
  pack back until its running requests had ended.
- **cancel** names live request ids. It returns once that work is quiet. Every
  cancelled request still ends with its own terminal response. Cancelling a
  finished request succeeds; cancelling an unknown id fails.
- **infer stream** emits chunks numbered from zero without gaps, then exactly
  one end event. If the client goes away, the engine cancels the request and
  waits for the end event before releasing its memory.
- **A text generation** *should* report how the reply ended, so that the engine
  can tell a finished reply from one cut off at its token limit. Native: the
  result's `metadata_json` is

  ```json
  {"generation": {"finish_reason": "length", "prompt_tokens": 12, "completion_tokens": 8}}
  ```

  `finish_reason` is `stop` when the model ended the reply (an end token or a
  stop marker) and `length` when the token limit did. `completion_tokens`
  leaves the end token out. A stream reports it in one last chunk that has
  `output_count` 0; every other chunk has exactly one output. A request that
  fails or is cancelled reports nothing. Without a report the engine answers
  `stop` and estimates the counts. The engine ignores members of
  `metadata_json` it does not know.
- A managed backend may declare `openai_wire`: the engine then passes OpenAI
  API requests through unchanged and the adapter translates them. Credentials
  never reach the backend.

## 6. Errors

Both transports use the same error kinds:

| Kind | Native status | Managed code |
|---|---|---|
| Invalid argument | `KAPSL_STATUS_INVALID_ARGUMENT` | `invalid_argument` |
| Incompatible version | `KAPSL_STATUS_INCOMPATIBLE_ABI` | `incompatible_protocol` |
| Not supported | `KAPSL_STATUS_UNSUPPORTED` | `unsupported` |
| Cancelled | `KAPSL_STATUS_CANCELLED` | `cancelled` |
| Backend failure | `KAPSL_STATUS_BACKEND_ERROR` | `backend_error` |
| Not ready | `KAPSL_STATUS_BACKEND_ERROR`, with a message | `not_ready` |
| Out of resources | `KAPSL_STATUS_BACKEND_ERROR`, with a message | `resource_exhausted` |
| Crash | `KAPSL_STATUS_PANIC` | process exit |

A native backend *must not* let a panic or exception cross the C boundary. A
managed backend that crashes, hangs or breaks the protocol is stopped as a
whole process group, or as a whole container; the engine waits until its
memory is really free and then starts it again with a fresh admission.

## 7. KV memory (optional)

A backend that shares the engine's KV memory declares `kv_participation` and
implements the KV reports.

- `kv_capabilities` says how the backend takes part: its tier, who owns the
  cache, and whether the engine sees the cache's layout.
- `kv_topology` gives the layout of the loaded model's cache. A backend whose
  pool is opaque to the engine (`metadata_mode: opaque`) has no layout to give
  and answers "unsupported"; in process, the report `null` says the same. So
  may a managed backend whose KV participant registers the layout itself over
  the KV connection. An in-process backend with a structured pool answers the
  layout.
- Out of process, the backend registers as a KV participant over the
  connection the engine passes at initialize (`kv_connection`), and follows the
  registration, lease, resize and detach rules of `kapsl-kv-abi`.
- The KV control plane names memory by the engine's device ids. From Kapsl
  0.3.4, `kv_connection.kapsl_memory_domains` lists the memory of the
  replica's devices under those ids, in the order of `devices` in initialize.
  A participant *must* name its memory by them in everything it sends the
  control plane: its registration, a request for a grant, a question about
  alignment. In a container they are not the numbers the adapter has for its
  devices. A backend that is given no such list uses the `device_id`s of
  initialize.
- Elastic KV is a pool the engine grows and shrinks while the model serves.
  `kv_connection.live_resize` carries what the model package says about it
  (`metadata.serving.kv.live_resize`):
  - An object when the package turns it on, with the engine's thresholds and,
    when the package names it, `maximum_concurrency`, the most requests at
    once the pool may grow to hold. The backend then registers a pool the
    engine can resize. A backend that cannot answers initialize with
    "unsupported". It *must not* ignore the switch.
  - `false` when the package turns it off. The backend *must not* register a
    pool the engine can resize.
  - Absent when the package does not say. The backend chooses, and what it
    registers tells the engine. The engine resizes a pool that can be resized
    with its default thresholds.
- In process, the backend asks the host for the `kapsl-kv-native` extension
  and maps the engine's KV pool through it.
- KV contents never travel in inference messages.

## 8. Conformance

A pack is accepted when it passes the conformance kit in [`conformance/`](conformance/).

- The kit loads the real pack the way the engine does: it validates the
  manifest, starts the entrypoint on its declared transport and compares
  describe with the manifest.
- It calls every method the pack declares, in order and out of order, and
  checks the results, the errors, cancellation, streaming order and cleanup.
- It needs no GPU. Performance is not part of conformance.

Two fake packs, one native and one managed, are kept in [`fakes/`](fakes/). Kapsl's own
tests install, select, load, run and unload them with an engine binary that has
never heard of them. That is the test that the engine names no backend.

## 9. Versions

This is version 1 of the contract. A change that alters an existing message,
field meaning or behavior needs a new version on the affected transport; the
engine refuses versions it does not know and never falls back to another one.
Adding an optional capability is not a new version.
