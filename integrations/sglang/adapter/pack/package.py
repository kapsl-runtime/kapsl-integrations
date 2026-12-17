#!/usr/bin/env python3
"""Lay out the SGLang pack and write its manifest (backend contract v1).

  package.py --adapter target/release/kapsl-sglang-managed --out DIR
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
    "backend": "sglang",
    "profile": "cu130",
    "runtime_abi": 1,
    "adapter_abi": "kapsl-managed-v1",
    "accelerator_profile": "cuda",
    "accelerator_requirements": {"kind": "cuda"},
    "minimum_cuda": "13.0",
    # The first driver branch for CUDA 13.0.
    "minimum_driver": "580.65.06",
    "execution_mode": "managed",
    "kv_mode": "native",
    "formats": ["safetensors"],
    "tasks": ["generate"],
    "capabilities": {
        "batching": False,
        "streaming": True,
        "cancellation": True,
        "memory_reporting": True,
        "governed_device_allocator": False,
        "scoped_device_allocator": False,
        "kv_participation": True,
        "concurrent_inference": True,
        "openai_wire": True,
    },
    "memory_behavior": {
        "planned_reporting": True,
        "live_reporting": True,
        "request_reporting": True,
        "synchronize_before_free": False,
    },
    # Fixed host memory and workspace of the SGLang process, before the model's
    # own weights and KV cache (the 0.3.2 certified pack's estimate).
    "memory": {
        "host_bytes": 536_870_912,
        "workspace_weight_ppm": 125_000,
        "minimum_workspace_bytes": 268_435_456,
    },
    # One scheduler rank on one CUDA device, and one replica per model: no
    # second SGLang replica has been verified on a GPU.
    "limits": {"tensor_parallel": 1, "replicas": 1},
    # Below vLLM: SGLang serves a SafeTensors model when it is named.
    "priority": 50,
    "entrypoint": "bin/kapsl-sglang-managed",
    "installer": {"kind": "extract"},
    "licenses": [
        {"name": "Apache-2.0", "path": "LICENSE", "url": "https://www.apache.org/licenses/LICENSE-2.0"}
    ],
}

if __name__ == "__main__":
    sys.exit(managed_pack.main(FIELDS, CRATE, CRATE.parent, __doc__))
