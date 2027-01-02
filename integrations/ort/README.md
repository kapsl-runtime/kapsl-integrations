# Kapsl ORT adapter

This crate is the out-of-tree, in-process ONNX Runtime backend pack for Kapsl.
It exports the backend-neutral `kapsl_backend_v1` C function table from the
published `kapsl-backend-abi = "=0.2.1"` crate. It does not depend on a sibling
SDK checkout, a Cargo path patch, or the legacy `kapsl-backends` ORT module.

## Implemented phase

The current `0.2.4` adapter implements the stateless task pipeline and ONNX
generation across the CPU, CUDA 12, and TensorRT 10 profiles:

- strict ABI/config/host-table and signed-pack-root validation;
- one retained process-wide ORT environment plus clean model load, unload,
  reload, health, and shutdown lifecycle;
- bounded, prewarmed session pools with shape-bucket LRU behavior matching the
  embedded CPU path; CUDA and TensorRT keep one session pool for every input
  shape, because each extra bucket session would upload another copy of the
  weights into the governed device pool;
- contiguous borrowed host tensor inputs without JSON or Base64 payloads;
- `float16`, `float32`, `float64`, `int32`, `int64`, and `uint8` tensors;
- named multi-input models and one primary raw ONNX output; as on the embedded
  path, request tensors a model does not declare are not sent to ORT, and a
  declared but missing `attention_mask` or `position_ids` input is synthesized;
- strict parsing of the published Kapsl manifest and a check of its model
  contract (format, model type and task) before an ORT session is created;
- raw forward, masked-mean/L2 embedding, classifier softmax, YOLO decode/NMS,
  and greedy CTC transcription output profiles, the last returning text when
  the package provides a vocabulary;
- detection boxes reported in original-image pixels (or model-input pixels)
  and clipped whenever vision preprocessing is configured, optional class
  `labels`, `tensor` or labeled `json` output, and rejection of unknown
  `metadata.detect` keys, all matching the embedded path;
- manifest-selected vision preprocessing from bounded JPEG/PNG bytes into
  normalized NCHW/NHWC tensors, including stretch and letterbox resize with
  the embedded path's single-precision geometry and RGB or BGR channel order;
- manifest-selected audio preprocessing from finite float32 PCM or WAV bytes
  (8/16/24/32-bit PCM or 32/64-bit float, any channel count, mixed to mono and
  resampled to the model rate) into log-mel tensors, including Slaney/HTK
  filters, log compression, feature normalization, layouts, and optional
  derived frame-count inputs, or into the waveform itself;
- autoregressive generation through the exact published
  `kapsl-llm = "=0.7.2"` crate, without a path patch or sibling checkout;
- bounded request-metadata decoding, UTF-8 prompt validation, request-scoped
  cancellation, continuous-batching policy, one-shot compatibility output, and
  repeated borrowed UTF-8 callbacks from the generation decode stream;
- request-coalescing batches that stack compatible tensors, perform one ORT
  run, split outputs in request order, and safely fall back for fixed-batch
  graphs;
- concurrent inference through the bounded session pool;
- adapter-owned result storage with explicit single and batch release ownership;
- planned/actual/request memory—including preprocessing resident and transient
  allocations—metrics, task-adjusted model info, and batching reports;
- pre/post-execution cancellation polling plus request-ID-scoped in-flight ORT
  run termination, with one shared termination handle for coalesced batches;
- live session-wait queue depth and cumulative pool wait count/duration in the
  standard engine metrics report;
- panic containment across every exported operation;
- real ORT identity-model tests for single, audio-preprocessed,
  task-postprocessed batch, concurrent, unload, and reload paths through the
  ABI v1 function table, plus a real tiny causal ONNX graph and tokenizer that
  prove two generation deltas, consumer cancellation, and one-shot collection;
- embedded-parity tests ported from the embedded detection and vision suites
  with the same numeric cases, plus real ORT fixed-detector and two-input
  graphs that prove coordinate mapping, JSON output, channel order, ignored
  undeclared inputs, and synthesized inputs through the ABI v1 function table.

Every profile advertises batching, streaming, concurrent inference, in-flight
cancellation, and memory reporting. Stateless tasks emit one borrowed stream
chunk; generation emits incremental UTF-8 chunks. The CPU binary claims only
CPU execution. Accelerator binaries additionally claim their exact provider
capabilities plus governed, scoped device allocation. No profile claims KV
participation.

## Accelerator implementation under host validation

The same crate now has three mutually exclusive build profiles:

- `profile-cpu` (the default) produces the `cpu` pack;
- `profile-cuda12` produces the `cuda12` pack and selects the CUDA provider;
- `profile-tensorrt10` produces the `tensorrt10` pack and selects TensorRT
  followed by CUDA for unsupported TensorRT nodes.

Each binary exports only its own execution and governed-allocation capability
bits. Initialization fails unless the signed pack profile, canonical provider,
accelerator class, governed-memory flag, and host callback table agree exactly.
Accelerator sessions take device memory only from the governed environment
allocator, and their accelerator provider must register or the load fails: the
adapter never substitutes the CPU provider for a missing or broken CUDA or
TensorRT provider.

Accelerator sessions do not set ORT's `session.disable_cpu_ep_fallback`. ONNX
Runtime 1.23.2's CUDA provider deliberately leaves small shape-computation
subgraphs (for example `Shape -> Gather -> Cast`) to the CPU provider, and that
option rejects any graph with a node on the CPU provider, so `0.2.0` failed
ordinary transformer exports such as GPT-2 on every GPU. ORT 1.23.2 offers no
way to accept those nodes while still rejecting operators that lack a CUDA
kernel, so such operators also run on the CPU provider; ORT logs a warning
whenever a node is not placed on the requested providers. CPU-provider nodes
use host memory only: host/device copies are CUDA-provider nodes whose device
buffers come from the governed allocator.

The accelerator allocator is environment-global per CUDA device, as required
by ORT, but registers every Kapsl model/replica host as a separate client. A
scoped session-build or inference call forwards an aligned allocation request
to that client's ABI callbacks and stores the exact returned identity for the
matching free. An allocation from an unscoped ORT provider thread fails closed
instead of being attributed to another model. Host-only tests exercise this
routing with aligned host-memory probes; they do not load a CUDA driver or
claim GPU certification.

The engine names a GPU by its number in the NVIDIA driver (NVML). CUDA numbers
only the GPUs of this process, in an order that `CUDA_VISIBLE_DEVICES` and
`CUDA_DEVICE_ORDER` change. `src/device.rs` matches the two by PCI bus id when a
model's adapter is initialized. ONNX Runtime and `kapsl-llm` get CUDA's number;
memory requests and memory reports keep the engine's. A GPU that the process
cannot see is refused; the model never goes to another one.

Generation uses the published `kapsl-llm` device-allocation scope provider.
Model load, replica workspaces, individual requests, and request batches carry
explicit ABI scope IDs plus model/replica/request ownership into the same
governed allocator. Invalid, missing, or foreign scope ownership fails closed;
the adapter never substitutes the CPU provider.

Stateless CUDA/TensorRT sessions use one intra-op CPU thread. Execution stays on
the accelerator, while request concurrency comes from the adapter's session
pool. This prevents idle ORT CPU workers from consuming the engine's CPU budget
for every prewarmed session.

`onnx_tuning.intra_op_threads` sets the intra-op thread count of every session
a CPU pack opens for a stateless model. The adapter opens up to
`peak_concurrency_hint` sessions and each has a thread pool of its own, so the
count applies to each session, not to the model as a whole. Without it each
session keeps ONNX Runtime's default of one thread per physical core. CUDA and
TensorRT sessions keep their one thread.

### Host memory in the reports

A graph can keep its tensors in files beside the `.onnx` file (external data).
`planned_memory` and `actual_memory` read the size of every tensor from the
graph and count these too, for each session of a stateless model:

| Profile | Host memory of a session |
|---|---|
| `cpu` | the `.onnx` file and the tensors beside it, with every fp16 tensor at twice its size: ONNX Runtime converts most of them to fp32 on the first run and keeps the result |
| `cuda12`, `tensorrt10` | the `.onnx` file: ONNX Runtime maps the files beside it and copies their tensors to the device |

### Device memory in the reports

`planned_memory` has a row for the working memory of runs: a quarter of the
model, tensors beside the graph included, and at least 256 MiB. For a
single-file model the engine plans the same bytes for a pack that reports none,
so there the row changes no load.

`planned_request_memory` has a device row only for a stateless model on the
`cuda12` profile whose package sets `metadata.serving.kv.live_resize`. An
engine without elastic memory for ONNX models still holds a request to that
row and may refuse it, so leave the switch off there.

The row comes from the peaks the pack records while the model runs, one for
each input size. Every row has an eighth on top:

| Input size | Planned | Row ID |
|---|---|---|
| One session ran it twice | the highest peak | `request:device-workspace:measured` |
| Ran, but not twice on one session | twice the peak | `request:device-workspace:estimated` |
| New, a size of the same inputs is known | the smallest estimate from a known size: in proportion to the batch, squared for every other dimension that is larger | `request:device-workspace:estimated` |
| Nothing comparable ran | a quarter of the model, at least 256 MiB | `request:device-workspace:estimated` |

An estimate may be far too high. It is meant to make room, and only a measured
row should refuse a request. The pack remembers 256 sizes and forgets them all
when the model is unloaded.

A host-only regression counts actual ORT worker creation across four sessions
per profile and verifies tensor output without registering a GPU provider.

Unload drops sessions and generation state before synchronizing and freeing
any retained allocations for that model/replica. Failed synchronization or frees
fail unload and preserve allocation identities for retry. Terminal shutdown
detaches callback pointers even when reclamation fails; the host retains its
authoritative handles for final reclamation or quarantine. Host-only regressions
cover retained allocations, failed frees, failed synchronization, replica
isolation, and cleanup before reload. CPU ABI tests also verify that a real
generation failure after one token returns an error and recovers after reload.

Signed `0.2.0` CPU/CUDA/TensorRT archives have been published for Linux x86-64.
The manual Vast trial found accelerator generation and allocation-cleanup
failures; it did not qualify a release. The `0.2.1` source includes cleanup and
published SDK error-propagation fixes. Accelerator graph execution and signed
packs for the other retained platforms still require qualification. PR checks
remain host-only; the 1.5× startup threshold is unchanged.

The engine host calls the adapter's `cancel(request_id)` hook when its request
token fires. The adapter keeps each request registered from preprocessing
through postprocessing and attaches a private, non-preallocated ORT
`RunOptions` handle during graph execution. Cancellation before attachment is
remembered, and cancellation during a run invokes ORT termination immediately.
Cancelling a completed request succeeds. An unknown request ID returns
`KAPSL_STATUS_INVALID_ARGUMENT`. Cancelling one request in a coalesced ABI batch cancels the
whole all-or-nothing batch result.

## TensorRT generation shape profiles

TensorRT generation requires versioned configuration in the model manifest's
`metadata.ort.tensorrt` field. Its `version` is `1`; `models` maps each ONNX file's
path relative to the package's model root to an array of profiles. Each profile
contains `min`, `opt` and `max` maps from input names to shape arrays. Every stage
needs its own exact path entry. A missing entry is a load error.

[The tiny GPT-2 example](examples/tiny-gpt2-tensorrt-metadata.json) covers the
two-layer model used in the Vast diagnostic. Merge those fields into the
manifest's existing `metadata`, and use the actual relative ONNX filename.
Its dimensions are specific to that model; other models need their own head,
layer, width, sequence and batch dimensions. Ranges must cover the configured
scheduler and request limits. ONNX/TensorRT validates the graph's remaining
shape relationships during loading.

Each profile must name the same inputs in all three bounds, with matching
ranks and `0 <= min <= opt <= max <= i32::MAX`. Zero past length is supported.
For standard decoder inputs, mask length must equal sequence plus past length,
positions must match tokens, and KV inputs must agree on past length and batch.
This rejects the inconsistent implicit profile found during the Vast trial.
Multiple profiles preserve their order using the
[pinned ORT parser's repeated-input encoding](https://github.com/microsoft/onnxruntime/blob/a83fc4d58cb48eb68890dd689f94f28288cf2278/onnxruntime/core/providers/tensorrt/tensorrt_execution_provider_utils.h).

The integration binds these options to the actual model/stage path, provider
and device. It does not mutate `ORT_TENSORRT_*` environment variables or reuse
another model's settings. Provider registration errors abort loading. The
published SDK reapplies governed allocator use and disabled CPU fallback after
provider configuration.

## Which ONNX Runtime the GPU packs carry

Published CUDA and TensorRT packs carry Microsoft's official ONNX Runtime 1.23.2
GPU libraries, pinned by size and SHA-256. Session memory still comes from the
engine: ORT takes it from the governed environment allocator above. Each GPU pack
carries the core library under a name of its own (`libonnxruntime_kapsl_cuda12.so.1`,
`libonnxruntime_kapsl_tensorrt10.so.1`; soname and the adapter's link patched), so
the CPU pack's `libonnxruntime.so.1` and a GPU pack load side by side in one
engine. Before Kapsl 0.3.4 a CPU pack loaded first gave the GPU pack the CPU build.
Things in the official libraries outside the allocator's control:

- TensorRT allocates an output whose shape depends on the data itself;
- an allocation that the engine refuses reaches some ORT kernels of the
  TensorRT pack as a null pointer instead of an error. In the CUDA pack it
  raises `std::bad_alloc`, which ORT reports as the error of that run; this is
  tested with ORT on the CPU and not yet on a GPU;
- the CUDA and TensorRT packs in one process would still share
  `libonnxruntime_providers_shared.so`, which ORT loads with global symbols.

The [integration-owned provider runtime](runtime/README.md) is a patched build of
ORT that closes these gaps. It has not been qualified on a GPU and its libraries
are not released, so it is opt-in: the `scoped-provider-runtime` feature, and
`KAPSL_ORT_GOVERNED_RUNTIME_ROOT` for packaging.

## Runtime topology

Moving this adapter changes source and release ownership, not the process
boundary:

```text
kapsl-engine
  -> signed native-pack loader
  -> kapsl_backend_v1 (this cdylib)
  -> ONNX Runtime session (same process)
```

The host passes the canonical signed-pack root and already-resolved per-model
ORT tuning in `options_json`. The adapter does not reinterpret global process
configuration. Tensor bytes cross as direct borrowed views and outputs are
copied once into the engine's existing tensor packet, matching the embedded
path's ownership model.

## Manifest task contract

The adapter resolves `format`, `model_type`, and `task` through the published
`kapsl-core = "=0.5.2"` contract. Every profile accepts `forward`, `embed`,
`classify`, `detect`, `transcribe`, and `generate` for `model_type: causal-lm`.
Task-specific knobs remain in `metadata.embed`, `metadata.classify`,
`metadata.detect`, and `metadata.transcribe`, matching the embedded
implementation apart from the audio additions described at the end
of this section.

`metadata.detect` requires `num_classes` and accepts `score_threshold`,
`iou_threshold`, `max_detections`, `box_format` (`xywh` or `xyxy`),
`objectness`, `transposed`, `class_agnostic`, `labels`, `coordinates`, and
`output_format`. Any other key fails initialization, so a typo cannot silently
change behavior. The default output is a float32 `[N, 6]` tensor of
`[x1, y1, x2, y2, score, class_id]` rows. With `kind: vision` preprocessing,
boxes are reported in the original image's pixel coordinates
(`coordinates: original`, the default): the resize and letterbox pad are
undone, boxes are clipped to the image, and boxes left with no area are
dropped. `coordinates: model` keeps model-input pixels, clipped to the input.
Without vision preprocessing boxes stay in model-input space and unclipped.
`labels` must name every class. `output_format: json` requires `labels` and
returns a UTF-8 tensor of shape `[byte_len]` holding a JSON array of
`{"box": [x1, y1, x2, y2], "score": s, "class_id": n, "label": "name"}`
objects; with the default `tensor`, `labels` is only validated.

The first ABI tensor always binds to the model's first input, and every other
model input is matched by name. As in the embedded implementation, request
tensors the model does not declare are not passed to ORT, although embedding
pooling still reads an undeclared `attention_mask`. A declared input the
request omits is synthesized when its name contains `attention_mask` (all
ones) or `position_ids` (`0..sequence` per row), as an int64
`[batch, sequence]` tensor sized from the first two dimensions of the primary
tensor, and is counted in the request memory report. Any other missing input
is an invalid request. The embedded implementation's empty float16
`past_key_values` workaround is deliberately not reproduced: KV-cache decoders
are served by the `generate` task.

Generation accepts exactly one host UTF-8 tensor named `input`. ABI request
metadata carries `session_id` and the published `RequestMetadata` sampling
fields. The adapter assigns an ABI-derived request ID when none is supplied,
uses the backend's internal continuous scheduler, and copies no output across
the C boundary until the engine host consumes each borrowed delta callback.
Generation packages require `tokenizer.json` beside the ONNX model or at the
package root; normal `generation_config.json`, `config.json`, and manifest LLM
metadata remain owned by the published LLM implementation.

The [CPU generation case](tests/fixtures/generation/case.json) exercises the packaged
native adapter with the [conformance kit](../../contract/conformance/README.md).
It uses a small ONNX graph that repeats the prompt token, so the kit can check the
exact output and cancel a longer stream after its first chunk.

Input preprocessing is optional. With no `metadata.preprocess`, the first ABI
tensor is sent directly to ORT. `kind: vision` accepts a uint8 packet containing
JPEG/PNG bytes and supports `width`, `height`, `resize`, `layout`, `scale`,
`mean`, `std`, `pad`, and `channel_order` (`rgb`, the default, or `bgr`;
`mean` and `std` index the emitted channels). It also accepts bounded-decoder
controls `max_decode_width`, `max_decode_height`, and `max_decode_bytes`.

`kind: audio` accepts finite float32 mono PCM at `sample_rate`, or a uint8
packet holding a WAV file, the way vision accepts image bytes. WAV files may
hold 8/16/24/32-bit integer PCM or 32/64-bit float samples, plain or in
`WAVE_FORMAT_EXTENSIBLE`; their channels are averaged to mono and they are
resampled to `sample_rate` with a Kaiser-windowed sinc filter. A data chunk
that declares more bytes than the file holds is read to the end of the file,
as written by a recorder streaming to a pipe. `features` selects what the model
receives: `log_mel` (the default) supports `n_fft`, `hop_length`, `n_mels`,
`f_min`, `f_max`, `mel_scale`, `norm`, `log`, `power`, `center`, `normalize`
(`none` or `per_feature`), `normalize_eps`, and `layout`; `waveform` sends the
samples themselves as `[1, samples]`, for wav2vec2-style models, with
`normalize` `none` or `per_utterance` (`(x - mean) / sqrt(variance +
normalize_eps)`; `normalize_eps: 1e-7` matches Hugging Face's wav2vec2
feature extractor). When `length_input` is set, the adapter derives that
int32/int64 input from the actual emitted frame (or sample) count and replaces
any stale client value with the same name.

`metadata.transcribe` accepts `blank_id` (default 0), `collapse_repeats`
(default true), `vocabulary`, and `word_delimiter` (default `|`). Without a
vocabulary the result is an int32 `tokens` tensor of greedy CTC token ids.
With one it is a UTF-8 `text` tensor of shape `[byte_len]`: `vocabulary` is
either the token list itself, in id order, or a path relative to the package
root naming a JSON object of token to id (Hugging Face's `vocab.json`), a JSON
array of tokens, or a text file with one token per line. The file is read when
the model loads. Decoding drops special tokens written as `<...>` or `[...]`,
writes the word delimiter and SentencePiece's `▁` as spaces, and collapses
runs of whitespace.

## Validation

```bash
cargo fmt --all -- --check
cargo clippy -p kapsl-backend-ort --all-targets --locked -- -D warnings
cargo test -p kapsl-backend-ort --locked
cargo test -p kapsl-backend-ort --no-default-features --features profile-cuda12 --locked
cargo test -p kapsl-backend-ort --no-default-features --features profile-tensorrt10 --locked
cargo build -p kapsl-backend-ort --no-default-features --features profile-cpu --release --locked
python3 -m unittest discover -s integrations/ort/conformance/tests -v
```

Pull requests run the CPU suite, compile and test both accelerator contracts
with host-memory probes, and verify that the CPU release library exports the
backend-neutral entrypoint. These checks neither install a GPU runtime nor
measure accelerator performance. Real GPU conformance is deliberately absent
from branch, pull-request, beta, and prerelease workflows.

The [`conformance/`](conformance/README.md) harness is the canonical CPU
embedded-versus-packaged retirement gate. It owns both runtime processes,
runs an ABBA sequence, and records correctness, latency, throughput, memory,
route-selection, process-identity, and teardown evidence. Engine CI consumes
it from the same exact integrations commit used to build the candidate pack.

The Linux x86_64 archives are assembled by the reproducible, fail-closed
workflow in [`packaging/`](packaging/README.md). It verifies the ABI symbol and
pack-local dynamic dependency closure, authenticates the official CPU and GPU
runtimes, includes Kapsl/ORT/Rust/NVIDIA/zlib notices and build provenance,
enforces the GLIBC 2.35 compatibility ceiling, emits engine manifest templates,
and can create detached domain-separated Ed25519 signatures without ever placing
the private key in a pack.

A Rust dependency update can reuse a governed C++ runtime only when the
artifact lock explicitly records the exact build and packaging Cargo manifest
hashes as compatible. Every other native recipe hash, the runtime namespace,
the original provenance hash and every library hash still must match. The
`kapsl-llm` updates from `0.3.6` to `0.3.7`, to `0.3.11`, to `0.4.0` (together
with `kapsl-core` `0.4.0`), to `0.4.1`, to `0.6.1` and to `0.7.2` (together
with `kapsl-core` `0.5.2`), the change that made the runtime opt-in and the one
that added `kapsl-hal` `0.4.0` each have such a record; they leave the adapter
version and all C++ build inputs unchanged. Adapter `0.2.4` has a record too, but not a runtime: the library names
contain the adapter version, and the locked libraries are those of `0.2.3`. A
pack with the source-built runtime is refused until the runtime is built for
`0.2.4`. Published packs do not use it.

## Remaining migration gates

1. Compile the integration-owned governed CUDA/TensorRT runtimes on Linux,
   review immutable artifact locks and build signed candidate packs.
2. Verify the actual engine route on the authorized manual Vast instance:
   model/replica allocation ownership, mixed-backend isolation, generation,
   streaming, batching, cancellation, unload/reload, reclamation, output and
   existing performance gates. Retain loaded-library paths and hashes.
3. Preserve every retained platform and task before retiring embedded ORT.
   Complete llama.cpp, managed-backend and remaining compute migrations before
   claiming engine neutrality.
4. Publish the final engine release only after neutrality and qualification.
   Automatic real-GPU release workflows remain stable-tag-only; PR workflows
   remain host-only. Keep the 1.5× startup threshold and 30-second polling, and
   verify all instance/storage/firewall/runner teardown.
