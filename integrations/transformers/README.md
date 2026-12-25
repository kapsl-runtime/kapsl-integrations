# Kapsl Transformers backend

Serves Hugging Face embedding, classification and rerank models straight from
their SafeTensors files, with PyTorch. No conversion to ONNX or GGUF.

It is a managed pack (`kapsl-managed-v1`): the engine starts
`bin/kapsl-transformers` as a child process and talks to it in JSON lines. The
adapter is a [`ManagedBackend`](../managed-adapter/python) that calls
[Transformers](https://github.com/huggingface/transformers) and, for `embed`
and `rerank`, [Sentence Transformers](https://www.sbert.net).

**Status.** Not released. Tested on a CPU only; it has not run on a GPU yet.
It needs an engine that chooses packs by their manifest (0.3.3).

| | |
|---|---|
| Pack | `transformers`, alias `pytorch` |
| Profiles | `cpu`, `cu130` (one CUDA device); `cpu-container`, `cu130-container`, the same in the container image of the Kapsl release; Linux x86_64 |
| Format | `safetensors`: `model.safetensors`, or the shards in `model.safetensors.index.json` |
| Model types | `embedding`, `seq-classifier` |

## Tasks

| Task | Input | Output (float32) |
|---|---|---|
| `embed` | One or more texts, or the token IDs of each | `[texts, dimension]` |
| `rerank` | A query, then one or more documents | `[documents]` |
| `classify` | A text | `[1, classes]` probabilities |

- **Pooling is the model's own.** It comes from `modules.json` and the folders
  it names, so package the whole model folder. A model without `modules.json`
  gets the mean of its token vectors, and the adapter logs that.
- **Embeddings have length 1**, unless `normalize` is false.
- **A rerank model** is a sequence classifier with one label. Its scores pass
  through the activation the model names, as in Sentence Transformers.
- **A text that is too long is refused**, not cut. Only its own request fails.

## Settings

`metadata.serving.transformers` in the model package. An unknown setting is an
error. The schema is [`settings-schema.json`](settings-schema.json).

| Setting | Default | |
|---|---|---|
| `max_batch_tokens` | 16384 on a GPU, 4096 on a CPU | Tokens, padding included, that run at once. Most of the memory beside the weights follows from this. |
| `max_length` | The model's own limit, at most 8192 | Tokens per text; for `rerank`, per query and document together. |
| `dtype` | `auto` | `float32`, `float16` or `bfloat16`. `auto` keeps the saved type, or uses `float32` on a CPU. |
| `normalize` | `true` | `embed` only. `metadata.embed.normalize` does the same. |

`metadata.classify.apply_softmax: false` returns logits instead of
probabilities.

## Batching

The engine hands requests over one by one. While a batch runs, the texts of
new requests wait, and the next batch takes as many of similar length as
`max_batch_tokens` allows, at most 256. The oldest text always goes next.

## Memory

The plan has three parts.

| Part | From |
|---|---|
| Weights | The headers of the SafeTensors files, in the type they run in |
| Workspace | The largest batches `max_batch_tokens` allows, and 30% for PyTorch's allocator |
| The process, and on a GPU its CUDA context | Fixed estimates |

The workspace is counted, not guessed: the adapter runs the model's own code on
PyTorch's `meta` device, where tensors have a shape and no memory
([`workspace.py`](src/kapsl_transformers_adapter/workspace.py)). A model this
cannot be done for is refused, among them Longformer, XLNet and
mixture-of-experts models.

On a GPU the adapter caps PyTorch at the planned weights and workspace, and
runs the largest batches once while it loads. If the plan is too small, the
load fails; it never takes memory planned for another model.

### Elastic memory

These models have no KV cache, but most of the memory beside the weights is
the workspace for a full batch, and a model needs that only under load. When
the model package turns elastic memory on, the engine moves the workspace
between steps while the model serves
([contract](../../contract/CONTRACT.md), section 3):

- The steps are batches of 2048, 4096, 8192, ... tokens, up to
  `max_batch_tokens`. Steps that need the same memory are one.
- The model loads with the smallest. It asks for the step that its recent
  batches would have filled, or that a waiting text needs.
- A larger step is used only after its largest batch has run once. If that
  fails, the model keeps the step it had.
- Before a step down is reported, the running batch has ended and PyTorch has
  given the memory back.
- A text with more tokens than the step waits for a larger one, and shorter
  texts pass it. If none is granted within 30 seconds, the request fails as out
  of resources.

It is meant for a GPU. It works on a CPU, but there a larger batch is no faster,
and trying one can take seconds.

Without elastic memory the workspace always has the largest step, and every
text within `max_length` fits at once.

## Safety

A model package cannot run code here. Weights are read from SafeTensors files
only, never from a pickle (`.bin`, `.pt`); Python code in the model folder is
not run; nothing is downloaded.

## Not supported

Text generation (use the vLLM, SGLang or llama.cpp pack), rerankers built on a
text generation model, models that need their own Python code, quantized
weights, images and audio.

## Package

```bash
python3 integrations/transformers/pack/package.py --profile cpu --out OUT
```

This writes `OUT/root/` (the adapter, the base package and
`backend-pack.json`) and `OUT/manifest.json`. A release adds the Python
environment as `bin/python`, resolved from
[`pack/requirements.txt`](pack/requirements.txt).

## Test

The tests make their own tiny models, so nothing is downloaded.

```bash
python3 -m pip install -r integrations/transformers/pack/requirements.txt jsonschema
cargo build --locked -p kapsl-backend-conformance
KAPSL_CONFORMANCE_TARGET_DIR=target/debug \
PYTHONPATH=integrations/transformers/src:integrations/managed-adapter/python/src \
    python3 -m unittest discover -s integrations/transformers/tests -v
```

The last test runs the [conformance kit](../../contract/conformance/README.md)
on the packaged backend, once for each task. Without
`KAPSL_CONFORMANCE_TARGET_DIR`, and on Windows, it is skipped.
