# Fake packs

Two backend packs that serve a fake model, one per transport. They exist to test
[the conformance kit](../conformance/) and, later, the engine itself: an engine
that installs, selects, loads and runs them names no backend.

| Crate | What it is |
|---|---|
| [`model/`](model/) | `kapsl-fake-backend`: the shared fake model. It echoes its input, streams a few chunks, reports memory, and honours cancellation. |
| [`native/`](native/) | `kapsl-fake-native-pack`: backend `fake-native`, a library that exports `kapsl_backend_v1`. |
| [`managed/`](managed/) | `kapsl-fake-managed-pack`: backend `fake-managed`, a process that speaks `kapsl-managed-v1`. |

Both declare profile `cpu`, format `kapsl-fake`, model type `fake-echo` and task
`generate`, and need no GPU.

## Model and settings

A model is a JSON file:

```json
{"kapsl_fake_model": 1, "output_name": "echo", "weight_bytes": 1048576}
```

`weight_bytes` is the memory the model's weights report once loaded. Any other
file fails to load. [`fake-model.json`](fake-model.json) and
[`not-a-model.json`](not-a-model.json) are one of each.

Settings, passed at initialize; any other key is refused:

| Setting | Default | Meaning |
|---|---|---|
| `chunk_delay_ms` | `5` | Pause before each stream chunk. |
| `stream_chunks` | `3` | Chunks per stream, unless the request's `metadata.max_new_tokens` says otherwise. |

The managed fake also reports a workspace. It is 256 bytes, or, when the model
package turns elastic memory on, 16, 64 or 256 bytes as the engine grants. An
input that is larger than an elastic workspace waits until the workspace grows.

## Faults

Setting `KAPSL_FAKE_PACK_FAULT` makes a pack break one rule of the contract, so
the kit's tests can show the kit catches it. An unknown name panics.

| Fault | Rule broken | Check that fails |
|---|---|---|
| `describe-mismatch` | Describe lists a format the manifest does not. | `describe` |
| `infer-before-load` | Inference works before load. | `infer.before-load-fails` |
| `stream-order` | Stream chunks go to the wrong request or skip a sequence number. | `infer-stream` |
| `ignore-cancel` | Cancel returns but the stream goes on. | `cancel.stream` |
| `leak-after-unload` | Memory stays reported after unload. | `unload.releases-memory` |
| `accept-unknown-settings` | Initialize accepts settings it does not declare. | `initialize.rejects-unknown-settings` |
| `early-report` | Native only: a stream says how it ended before its last chunk. | `infer-stream` |
| `ignore-elastic-switch` | Managed only: elastic memory is turned on and the pack plans as if it were not. | `elastic.load` |
| `refuse-to-wait` | Managed only: a request that needs more elastic memory fails at once. | `elastic.waits-for-growth` |
| `keep-shrunk-memory` | Managed only: the pack answers a shrink and keeps the memory. | `elastic.shrink` |
| `accept-any-grant` | Managed only: the pack accepts a grant below its smallest step. | `elastic.too-small-fails` |
| `keep-grown-memory` | Managed only: a model loaded again holds what it had grown to. | `elastic.reload` |

## Packaging

[`package_fakes.py`](package_fakes.py) lays the built fakes out as installed
packs, each with its pack directory and a manifest listing every file's SHA-256.
With a test Ed25519 key it also writes signed archives and a signed pack index:

```text
cargo build --locked -p kapsl-fake-native-pack -p kapsl-fake-managed-pack
python contract/fakes/package_fakes.py --target-dir target/debug --out <dir>
python contract/fakes/package_fakes.py --target-dir target/debug --out <dir> \
    --signing-key key.pem --public-key <raw public key, base64>
```

`--container-image <repository@sha256:digest>` makes the managed fake a container
pack that runs in that image. The fake needs only a C library as new as the
machine's that built it. Signing needs OpenSSL 3. [`case.json`](case.json) is the conformance case for
both fakes.
