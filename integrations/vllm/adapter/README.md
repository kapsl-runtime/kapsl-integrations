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

`kv_cache.mode` `auto` and `fixed` need a KV grant from the engine, which the
contract does not carry yet; until it does they fail at load with
`unsupported`. `legacy_fraction` works.

## Package

```bash
cargo build --release --locked -p kapsl-vllm-adapter
python3 integrations/vllm/adapter/pack/package.py \
    --adapter target/release/kapsl-vllm-adapter --out OUT [--python PYTHON]
```

This writes `OUT/root/` (the pack's files and its `backend-pack.json`) and
`OUT/manifest.json`, the pack manifest with every file's SHA-256. A release
lays the certified Python environment out as `bin/python` before packaging.

## Test

```bash
cargo test --locked -p kapsl-managed-adapter -p kapsl-vllm-adapter
cargo build --locked -p kapsl-backend-conformance -p kapsl-vllm-adapter
KAPSL_CONFORMANCE_TARGET_DIR=target/debug \
    python3 -m unittest discover -s integrations/vllm/adapter/tests/conformance -v
```

The last command packages the adapter with
[`tests/conformance/stub_python.py`](tests/conformance/stub_python.py) as its
Python, a stand-in that passes the environment probe and serves `/health` and
the OpenAI completion routes, then runs the
[conformance kit](../../../contract/conformance/README.md) on it with
[`tests/conformance/case.json`](tests/conformance/case.json). It needs no GPU
and no vLLM. The manifest check needs `jsonschema` 4.18 or later and is
skipped without it.
