#!/usr/bin/env python3
"""Lay out the vLLM pack and write its manifest (backend contract v1).

  package.py --adapter target/release/kapsl-vllm-adapter --out DIR
             [--python FILE] [--kapsl-version 0.3.3]

See integrations/managed-adapter/packaging/managed_pack.py for the layout.
"""

import sys
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CRATE.parents[1] / "managed-adapter" / "packaging"))

import managed_pack  # noqa: E402

# Identity, formats, tasks and capabilities must agree with the adapter's
# descriptor (src/backend.rs).
FIELDS = {
    "schema_version": 1,
    "backend": "vllm",
    "profile": "cu130-flash-attn",
    "runtime_abi": 1,
    "adapter_abi": "kapsl-managed-v1",
    "accelerator_profile": "cuda",
    "accelerator_requirements": {"kind": "cuda"},
    "minimum_cuda": "13.0",
    "execution_mode": "managed",
    "kv_mode": "shared_pool",
    "formats": ["safetensors"],
    "tasks": ["generate"],
    "capabilities": {
        "batching": False,
        "streaming": True,
        "cancellation": True,
        "memory_reporting": True,
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
        "kv_participation": False,
        "concurrent_inference": True,
        "openai_wire": True,
    },
    "memory_behavior": {
        "planned_reporting": True,
        "live_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": False,
    },
    "priority": 0,
    "entrypoint": "bin/kapsl-vllm-adapter",
    "installer": {"kind": "extract"},
    "licenses": [
        {"name": "Apache-2.0", "path": "LICENSE", "url": "https://www.apache.org/licenses/LICENSE-2.0"}
    ],
}

if __name__ == "__main__":
    sys.exit(managed_pack.main(FIELDS, CRATE, CRATE.parent, __doc__))
