# kapsl-vllm-adapter

The vLLM backend as a managed pack (`kapsl-managed-v1`). The engine starts
`bin/kapsl-vllm-adapter` as a child process and talks to it in JSON lines; the
adapter starts vLLM's OpenAI server on a loopback port with the pack's Python
and forwards requests to it. vLLM and the KV planner stay in the adapter's
process group, so stopping the adapter stops them too. Linux only.

| Piece | Where |
|---|---|
| Settings (`metadata.serving.vllm`) | [`settings-schema.json`](settings-schema.json), checked strictly at initialize |
| Certified Python environment | [`src/environment.rs`](src/environment.rs); override with `KAPSL_VLLM_PYTHON` |
| Memory plan (weights, workspace, CUDA graphs, process overhead) | [`src/memory.rs`](src/memory.rs) |
| KV planning (`kv_cache.mode` auto or fixed) | [`src/planner.rs`](src/planner.rs) |
| vLLM command line | [`src/launch.rs`](src/launch.rs) |

With `kv_cache.mode` `auto` (the default) or `fixed`, the adapter plans the
cache, asks the engine for that memory over the KV control socket (KV ABI 1.7,
[`grants.rs`](../../managed-adapter/src/grants.rs)) and starts vLLM with exactly
what it was granted. A load the engine has no memory for fails with
`resource_exhausted`. `legacy_fraction` asks for no grant.

## Compilers

The adapter starts vLLM with `VLLM_USE_FLASHINFER_SAMPLER=0`. FlashInfer's
top-k/top-p sampler compiles GPU code on first use and needs an `nvcc` that
fits the pack's CUDA 13.0 headers; PyTorch's sampler needs none. On a host that
has such an `nvcc`, `VLLM_USE_FLASHINFER_SAMPLER=1` in the engine's environment
turns FlashInfer's sampler on.

vLLM compiles the model with `torch.compile`, which runs Triton kernels. Triton
compiles one C file, its launcher, on first use. The pack brings that file
compiled (`add-triton-launcher.py` in the engine repository), so the host needs
no C compiler. An environment set with `KAPSL_VLLM_PYTHON` does not, and needs
`gcc` on the host.

## Elastic KV

On one GPU with `kv_cache.mode: auto` the pool is elastic: the engine grows and
shrinks it while vLLM serves. It starts at the size a fixed pool has and never
grows past it, unless the package sets `maximum_concurrency`.

| `metadata.serving.kv.live_resize` | Pool |
|---|---|
| not set | elastic on one GPU; fixed on several, with `kv_cache.min_bytes` or `strict: true`, in the other modes, and for a connector that needs `--no-async-scheduling` to resize |
| `true` or an object | elastic; a model that cannot have one is refused |
| `false` | fixed |

A model that cannot have the elastic pool it would get by default is started
with a fixed one, and the adapter's log says why. That covers what is found
before vLLM starts: a cache layout vLLM cannot change, or a GPU that cannot map
memory in pieces.

## Package

```bash
cargo build --release --locked -p kapsl-vllm-adapter
python3 integrations/vllm/adapter/pack/package.py \
    --adapter target/release/kapsl-vllm-adapter --out OUT [--python PYTHON]
```

The pack is `vllm`/`cu130-flash-attn`, the names the engine's backend index
uses. This writes `OUT/root/` (the pack's files and its `backend-pack.json`) and
`OUT/manifest.json`, the pack manifest with every file's SHA-256. A release
lays the certified Python environment out as `bin/python` before packaging.

## Test

```bash
cargo test --locked -p kapsl-managed-adapter -p kapsl-vllm-adapter
cargo build --locked -p kapsl-backend-conformance -p kapsl-vllm-adapter -p kapsl-sglang-managed
KAPSL_CONFORMANCE_TARGET_DIR=target/debug \
    python3 -m unittest discover -s integrations/managed-adapter/tests/conformance -v
```

The last command packages this adapter and the SGLang one with
[`stub_python.py`](../../managed-adapter/tests/conformance/stub_python.py) as
their Python, a stand-in that passes the environment probe and serves
`/health` and the OpenAI completion routes, then runs the
[conformance kit](../../../contract/conformance/README.md) on each with its
`tests/conformance/case.json` ([this pack's](tests/conformance/case.json)).
It needs no GPU and no vLLM. The manifest check needs `jsonschema` 4.18 or
later and is skipped without it.
