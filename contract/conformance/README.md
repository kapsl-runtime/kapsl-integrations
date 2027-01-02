# Conformance kit

`kapsl-conformance` checks a backend pack against [the backend contract](../CONTRACT.md).
It needs no engine and no GPU. It loads the pack's real entrypoint the way the
engine does and calls every method the pack declares.

```text
cargo build --locked -p kapsl-backend-conformance
target/debug/kapsl-conformance --manifest <manifest.json> --root <pack dir> --case <case.json> [--json <report.json>]
```

- `--manifest` is the signed pack manifest (or an installed-pack record that
  wraps it in `{"manifest": ...}`).
- `--root` is the unpacked pack directory. The entrypoint path in the manifest
  is resolved under it.
- `--case` names the model and requests to run (see below).
- `--json` also writes the report as JSON.

Exit status: `0` every check passed, `1` a check failed, `2` bad arguments,
`3` a pack call hung for more than 120 seconds.

## What it checks

The kit prints one line per check: `PASS` or `FAIL`, the check id, and a detail.

| Check | What a pack must do |
|---|---|
| `manifest.files` | Every file in `files` has the listed SHA-256, and the entrypoint is listed. |
| `manifest.payload` | `backend-pack.json` in the pack agrees with the manifest. |
| `native.entrypoint`, `native.table` | The library exports `kapsl_backend_v1`, and the table's prefix, size, functions and capability bits are consistent. |
| `managed.entrypoint` | The process starts with `--kapsl-managed-protocol=1` and speaks JSON lines. |
| `container.image` | Container packs only: the image is pinned by digest and Docker has it. |
| `describe` | Describe matches the manifest: backend, version, profile, formats, tasks, capabilities, transport. |
| `initialize.rejects-unknown-settings` | Initialize fails on a setting the pack does not declare. |
| `load.invalid-model-fails`, `health.after-failed-load`, `shutdown.after-failed-load` | A bad model fails to load and leaves the instance healthy and able to shut down. |
| `reports.before-load`, `infer.before-load-fails` | Reports work before load; inference does not. |
| `planned-memory`, `planned-memory.allocates-nothing` | Planning reports memory without allocating it. |
| `load`, `load.twice-fails`, `reports.loaded` | Load works once; model info, metrics and memory reports are valid afterwards. |
| `kv.capabilities`, `kv.topology` | With `kv_participation`: the pack says how it takes part in the engine's KV memory and gives the layout of its cache. Both reports are validated. "unsupported" (in process also the report `null`) is accepted for the layout from a pack with an opaque pool and from a managed pack (CONTRACT.md section 7). |
| `request-memory` | Per-request memory estimates are valid. |
| `infer`, `infer.concurrent` | Inference returns the expected output, also with concurrent requests when declared. A generation report in a native result is valid (CONTRACT.md section 5). |
| `infer-batch` | A batch returns one result per request (when declared). |
| `infer-stream` | A stream sends at least one chunk, in order, for its own request (when declared). A native generation report is valid and comes last. |
| `cancel.stream`, `cancel.finished-succeeds`, `cancel.unknown-fails` | Cancel stops a stream, succeeds on a finished request and fails on an unknown one. |
| `elastic.off` | With `elastic_memory`: the demand is empty while the model package leaves it off. |
| `admission.foreign-grant-fails`, `protocol.clean` | Managed only: a grant for another request is refused, and the process never broke the protocol. |
| `unload`, `infer.after-unload-fails`, `unload.releases-memory` | Unload works, inference fails afterwards, and loaded memory is released. |
| `reload`, `shutdown` | The instance loads again after unload and shuts down cleanly (a managed process must exit with success). |

A managed pack that declares `elastic_memory` then runs a second instance with
elastic memory turned on (CONTRACT.md section 3):

| Check | What the pack must do |
|---|---|
| `elastic.initialize`, `elastic.before-load` | The switch is accepted. Without a model the demand is empty and a resize fails. |
| `elastic.load` | Each elastic allocation is planned at its smallest step and holds it after load, and the case's `request` is served. |
| `elastic.waits-for-growth` | `elastic_request` waits, the demand requires a larger step, and the request is served once the step is granted. With `concurrent_inference`, `request` is served meanwhile. Not run without an `elastic_request`. |
| `elastic.grow`, `elastic.shrink` | The pack stays within a larger and a smaller grant, in its demand report and in live memory, and serves with both. |
| `elastic.overlaps-inference` | Requests, a shrink and a demand report sent together all succeed. |
| `elastic.too-small-fails` | A grant below the smallest step fails as out of resources and changes nothing. |
| `elastic.reload` | Unload releases memory the model had grown to, and the model loads again at its smallest step. |
| `elastic.protocol-clean`, `elastic.shutdown` | The process never broke the protocol and exits with success. |

A pack that runs in a container is stopped once more, on purpose:

| Check | What the pack must do |
|---|---|
| `container.stop-during-request` | A container that is stopped while `stream_request` runs is gone afterwards. Not run without a `stream_request`. |

Checks for capabilities a pack does not declare (concurrency, batching,
streaming, cancellation, elastic memory) are not run.

## Container packs

A pack whose manifest has a `container` runs its entrypoint in that image, on
Linux with Docker, under the engine's rules (CONTRACT.md, "Running in a
container"): the pack and the folders of the case's models are mounted read-only
at the same paths, the working directory is the only writable place, the
container runs as your user with no capabilities and no network, and it gets only
the GPUs of the case. A shutdown or a stop counts once Docker no longer lists the
container.

The kit never pulls. Pull the image first, by its digest. A case's `cuda`
device ids are the numbers `nvidia-smi` shows; the adapter sees them numbered
from 0. Model files must be real files: a link that leaves the model's folder
leads nowhere in the container.

## Case file

```json
{
  "model": "fake-model.json",
  "invalid_model": "not-a-model.json",
  "devices": [{"kind": "cpu", "device_id": 0}],
  "settings": {"chunk_delay_ms": 20},
  "model_manifest": {},
  "request": {"input": {"shape": [5], "dtype": "utf8", "data_base64": "aGVsbG8="}},
  "stream_request": {"input": {"shape": [5], "dtype": "utf8", "data_base64": "aGVsbG8="},
                     "metadata": {"max_new_tokens": 500}},
  "expect_output": {"shape": [5], "dtype": "utf8", "data_base64": "aGVsbG8="}
}
```

Paths are relative to the case file. `kv_connection` (optional) is passed to a
managed pack at initialize, for packs that share the engine's KV memory and
need its KV control connection. `stream_request` is needed when the pack
declares streaming and cancellation; it must stream at least two chunks, slowly
enough to cancel after the first. `expect_output` is optional. For a pack with
elastic memory, `request` must fit the smallest step, and `elastic_request`
(optional) must not.
[`../fakes/case.json`](../fakes/case.json) is the case the fake packs run with.

## Tests

[`../tests/test_conformance_kit.py`](../tests/test_conformance_kit.py) packages
the [fake packs](../fakes/), runs the kit on them, and checks that every
deliberate fault in the fakes fails the check named for it:

```text
cargo build --locked -p kapsl-backend-conformance -p kapsl-fake-native-pack -p kapsl-fake-managed-pack
KAPSL_CONFORMANCE_TARGET_DIR=target/debug python -m unittest discover -s contract/tests -v
```

The container tests also need Linux, Docker and `KAPSL_CONFORMANCE_CONTAINER_IMAGE`,
an image that Docker already has, named by its digest.
