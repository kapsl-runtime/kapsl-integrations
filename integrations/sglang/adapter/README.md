# kapsl-sglang-managed

The SGLang backend as a managed pack (`kapsl-managed-v1`). The engine starts
`bin/kapsl-sglang-managed` as a child process and talks to it in JSON lines;
the adapter starts SGLang through the `kapsl_sglang_adapter.launch` launcher
of the pack's Python on a loopback port and forwards requests to SGLang's
OpenAI server. SGLang stays in the adapter's process group, so stopping the
adapter stops it too. Linux only, one CUDA device per instance.

The crate is not called `kapsl-sglang-adapter`: that is the Python plugin
([`../src/kapsl_sglang_adapter`](../src/kapsl_sglang_adapter)) that runs
inside SGLang and governs its KV pool.

| Piece | Where |
|---|---|
| Settings (`metadata.serving.sglang`) | [`settings-schema.json`](settings-schema.json), checked strictly at initialize |
| Certified Python environment | [`src/environment.rs`](src/environment.rs); override with `KAPSL_SGLANG_PYTHON` |
| Memory plan (weights, workspace, KV pool) | [`src/memory.rs`](src/memory.rs) |
| Launcher command line and KV participant configuration | [`src/launch.rs`](src/launch.rs) |
| The elastic pool's range and its KV grant | [`src/shared_pool.rs`](src/shared_pool.rs) |

SGLang allocates its own KV pool at startup (`--max-total-tokens`, from
`max_total_tokens` or 4096 tokens per request of the engine's target
concurrency), so the pool is part of the memory the engine admits at load,
sized from `config.json` or `kv_pool_bytes`. The plugin registers that pool
with the engine's KV control socket as an opaque participant.

With elastic KV the engine owns the pool and grows or shrinks it while SGLang
serves. Before each start the adapter asks
for the memory of the smallest pool, one full context, over the KV control
socket (KV ABI 1.7,
[`grants.rs`](../../managed-adapter/src/grants.rs)). The pool may grow to
`max_total_tokens`, or to 4096 tokens for each of `maximum_concurrency`
requests. A start the engine has no memory for fails with
`resource_exhausted`.

| `metadata.serving.kv.live_resize` | Pool |
|---|---|
| not set | elastic where that saves memory, else SGLang's own |
| `true` or an object | elastic |
| `false` | SGLang's own |

When the package does not set it, the pool is elastic if one full context
(`context_length`, or the model's own) fits in half of the pool SGLang would
allocate itself. The model also has to be of an architecture whose KV pool is
known to work (`LlamaForCausalLM`, `MistralForCausalLM`, `Qwen2ForCausalLM`,
`Qwen3ForCausalLM`), `kv_pool_bytes` must not be set, and the GPU must map memory
in pieces. With the default pool of 16,384 tokens that mostly means a package
that sets `context_length` to 8,192 or less.

## Package

```bash
cargo build --release --locked -p kapsl-sglang-managed
python3 integrations/sglang/adapter/pack/package.py \
    --adapter target/release/kapsl-sglang-managed --out OUT [--python PYTHON]
```

The pack is `sglang`/`cu130`, the names the engine's backend index uses.
This writes `OUT/root/` (the pack's files and its `backend-pack.json`) and
`OUT/manifest.json`, the pack manifest with every file's SHA-256. A release
lays the certified Python environment out as `bin/python` before packaging.

## Test

```bash
cargo test --locked -p kapsl-managed-adapter -p kapsl-sglang-managed
cargo build --locked -p kapsl-backend-conformance -p kapsl-vllm-adapter -p kapsl-sglang-managed
KAPSL_CONFORMANCE_TARGET_DIR=target/debug \
    python3 -m unittest discover -s integrations/managed-adapter/tests/conformance -v
```

The last command runs the [conformance kit](../../../contract/conformance/README.md)
on this pack and the vLLM one, each with a stub Python and its
[`tests/conformance/case.json`](tests/conformance/case.json); see the
[vLLM adapter's README](../../vllm/adapter/README.md#test). No GPU or SGLang
needed.
