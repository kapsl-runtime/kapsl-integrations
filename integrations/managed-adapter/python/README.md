# Kapsl managed adapter base package (Python)

`kapsl_managed_adapter` is what a Kapsl managed backend written in Python is
built on. A managed backend is a process the engine starts and talks to over
`kapsl-managed-v1`: JSON lines on stdin and stdout
([the backend contract](../../../contract/CONTRACT.md)). The package gives a
Python backend three things:

- **`ManagedBackend`**, an abstract class with one method per protocol
  command. Every Python backend subclasses it.
- **Typed messages** for everything that crosses the protocol: requests,
  tensors, memory reports, admission grants, the descriptor.
- **The protocol loop** (`run`), which reads commands, keeps the protocol's
  rules, calls the backend and writes the responses.

It is the Python counterpart of the Rust crate
[`kapsl-managed-adapter`](../), which the vLLM and SGLang adapters use. It
needs Python 3.10 or later and nothing outside the standard library.

**Status.** Not published. The conformance kit passes on the example pack
below on Linux with Python 3.10; the unit tests also pass on Windows. No
engine starts managed packs yet.

## A backend

```python
from kapsl_managed_adapter import (
    Capabilities, Descriptor, Failure, Health, ManagedBackend, MemoryReport, run,
)

class MyBackend(ManagedBackend):
    def descriptor(self):
        return Descriptor.for_pack(
            backend="my-backend", profile="cpu", pack_version="0.1.0",
            formats=["my-format"], tasks=["generate"],
            capabilities=Capabilities(streaming=True, cancellation=True),
        )

    async def initialize(self, owner, config): ...
    async def planned_memory(self, model_path): ...
    async def load(self, model_path, admission): ...
    async def infer(self, request, admission, cancel): ...
    async def infer_stream(self, request, admission, sink, cancel): ...
    # ... and the rest of ManagedBackend's abstract methods

if __name__ == "__main__":
    run(MyBackend())
```

[`examples/fake_pack`](examples/fake_pack/) is a complete backend, about 350
lines, with its launcher and its packaging script.

## What is enforced

A backend that does not follow the interface does not start, or its mistake
becomes an error response instead of a broken protocol.

| When | Check |
|---|---|
| Creating the backend | Python refuses to create a subclass that leaves an abstract method out. |
| Before the first command | The descriptor is valid (as the engine checks it). Every method is `async def`, except `descriptor` and `batching_policy`. A declared capability has its method: `batching` needs `infer_batch`, `streaming` needs `infer_stream`, `kv_participation` needs both KV reports, `elastic_memory` needs `memory_demand` and `resize_memory`. Otherwise the process exits with status 4. |
| Reading a command | Wrong types, unknown fields in the protocol's own messages, integers out of range and oversized frames are refused. Integers are exact; ids are never rounded through floats. |
| After each method | The return value has the declared type and is valid: a `MemoryReport` with distinct allocation ids, a tensor whose bytes fill its shape, batch results in the order of the requests, a `TensorPacket` for a tensor request. Anything else is answered with `backend_error`. |
| When a method raises | `Failure` is answered with its code. Any other exception is answered with `backend_error` and logged to stderr with its traceback. |

The loop also keeps the protocol's rules, so a backend's methods hold only
what the backend itself does:

- one owner per process, and a command id is used once;
- commands follow the lifecycle: `initialize`, `load`, inference, `unload`,
  `shutdown`. A backend never sees inference before a load;
- request ids are never reused. `cancel` returns after the named requests
  sent their last response; cancelling a finished request succeeds and an
  unknown one fails;
- stream chunks are numbered from zero and followed by exactly one end event;
- `unload` waits for running inference and a running resize;
- `memory_demand` and `resize_memory` reach the backend only while a model is
  loaded and the model package turned elastic memory on;
- `shutdown`, or the engine closing stdin, cancels running requests and then
  calls the backend's `shutdown`. A command still running after that (a
  `load`, a request that ignored its cancellation) is stopped and answered
  `cancelled`, so the acknowledgment of `shutdown` is the last frame.

[`tests/wire/frames.json`](../tests/wire/frames.json) holds frames exactly as
the Rust ABI crate `kapsl-managed-abi` writes them. A Rust test proves that,
and a Python test proves this package reads and writes the same frames, so
the two cannot drift apart unnoticed.

## Writing methods

- **Never block.** Methods are coroutines so the loop can read `cancel` while
  inference runs. Put blocking work (a model's forward pass, a file read) on
  an executor with `loop.run_in_executor`.
- **Cancellation.** `cancel.is_cancelled` can be polled from any thread;
  `await cancel.wait()` and `await cancel.until_cancelled(call)` serve
  coroutines. Once it is set, raise `Failure.cancelled()` promptly.
- **Streaming.** Send each output with `sink.send(output)`. Return to end the
  stream; raise to end it with an error.
- **Settings.** `config.options` holds the pack settings. Refuse a key the
  pack's settings schema does not declare; never ignore one.
- **Memory.** `planned_memory` allocates nothing. `load` stays inside
  `admission.limits`. After `unload`, `actual_memory` reports nothing for the
  model. Put the owner in allocation ids (`owner.model_id`,
  `owner.replica_id`).
- **Elastic memory.** A backend that declares `elastic_memory` reads the switch
  from `config.elastic_memory`. When it is on, plan and load each elastic
  allocation at its smallest step, answer `memory_demand` at once, and follow
  the grants of `resize_memory`. A request that does not fit waits for a larger
  grant. The example pack's `Workspace` does all of this
  ([the rules](../../../contract/CONTRACT.md#3-memory)).
- **Stdout.** `run` sends anything else written to stdout to stderr, so a
  library's `print` cannot corrupt a frame. Log to stderr.

## Packing

The engine starts a pack's `entrypoint` directly, with the one argument
`--kapsl-managed-protocol=1`. For a Python backend the entrypoint is a small
launcher that starts the pack's Python on the backend module; see
[`launcher.sh`](examples/fake_pack/launcher.sh). A shell launcher runs on
Linux and macOS; Windows needs an executable.

A launcher may put one argument before that one:
`--kapsl-pack-profile=<profile>`. It names the pack that starts the backend
when that is another pack than the one the backend was installed from: a pack
that runs this one in its container image starts this pack's backend, and the
engine knows the backend by the profile of the pack it started.
`pack_profile(own)` returns the named profile, or `own` when none was named.
Describe the backend with it and expect it at `initialize`, as the example
does.

A pack is self-contained: it carries its Python environment and a copy of
this package. [`package.py`](examples/fake_pack/package.py) lays the example
out and writes its manifest:

```text
root/bin/kapsl-fake-python-pack        the entrypoint
root/lib/kapsl_fake_python_pack.py     the backend
root/lib/kapsl_managed_adapter/        this package
root/LICENSE, backend-pack.json
manifest.json
```

## Tests

```text
PYTHONPATH=src python -m unittest discover -s tests -v
```

To also run [the conformance kit](../../../contract/conformance/) on the
example pack (Linux and macOS), build the kit first, from the repository
root:

```text
cargo build --locked -p kapsl-backend-conformance
KAPSL_CONFORMANCE_TARGET_DIR=target/debug PYTHONPATH=integrations/managed-adapter/python/src \
    python -m unittest discover -s integrations/managed-adapter/python/tests -v
```

Run the kit on your own pack the same way: it is the check that a backend
meets the contract.

## Not here yet

- The KV reports (`kv_capabilities`, `kv_topology`) are passed through as
  the KV contract's JSON; this package has no typed classes for them.
- Bytes in OpenAI wire messages are JSON arrays of numbers, as the protocol
  defines them today.
