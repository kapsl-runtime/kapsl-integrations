"""What a model needs, worked out from its files before anything is loaded.

The plan is also the limit: on a GPU, `models` caps PyTorch at the planned
weights and workspace and runs the largest batch once while loading. A model
whose plan is too small fails to load; it never takes memory the engine
promised to another model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from kapsl_managed_adapter import (
    Admission,
    Failure,
    InstanceIdentity,
    MemoryAllocation,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
)

from .files import ModelFiles

MIB = 1024 * 1024
# The process with PyTorch and Transformers imported, before any model.
HOST_PROCESS_BYTES = {"cpu": 768 * MIB, "cuda": 1536 * MIB}
# What the CUDA driver takes for a process, outside PyTorch's allocator.
CUDA_CONTEXT_BYTES = 512 * MIB
# `workspace` counts tensors. PyTorch's allocator takes more from the GPU than
# they need: it takes memory in pieces of 2 or 20 MiB and leaves gaps between
# the tensors in them. The limit in `backend` counts those pieces, so the plan
# does too: this much is added to every workspace, because small batches leave
# the largest gaps for their size, and the tensors count with this percentage.
# On an RTX 3090 three small models took 39 to 66 percent more than their
# tensors with the default batch.
WORKSPACE_MIN_BYTES = 96 * MIB
WORKSPACE_MARGIN = 150

FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
OTHER_BYTES = {"I64": 8, "U64": 8, "I32": 4, "U32": 4, "I16": 2, "U16": 2, "I8": 1, "U8": 1, "BOOL": 1}
TORCH_BYTES = {"float64": 8, "float32": 4, "float16": 2, "bfloat16": 2}
SAVED_NAMES = {"F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16"}


def run_dtype(files: ModelFiles, requested: str, device: str) -> str:
    """The type the weights run in. `auto` is the type most of them are saved
    in, but float32 on a CPU, where the 16-bit types are slow or missing."""
    if requested != "auto":
        return requested
    counts: dict = {}
    for saved, elements in files.tensors():
        if saved in FLOAT_BYTES:
            counts[saved] = counts.get(saved, 0) + elements
    if device == "cpu" or not counts:
        return "float32"
    return SAVED_NAMES[max(counts, key=counts.__getitem__)]


def weight_bytes(files: ModelFiles, dtype: str) -> int:
    """The saved tensors in the type they run in."""
    total = 0
    for saved, elements in files.tensors():
        if saved in FLOAT_BYTES:
            total += elements * TORCH_BYTES[dtype]
        elif saved in OTHER_BYTES:
            total += elements * OTHER_BYTES[saved]
        else:
            raise Failure.invalid_argument(f"the model has tensors of type {saved}, which this backend does not run")
    return total


@dataclass(frozen=True)
class Plan:
    """The memory of one loaded model."""

    # None on a CPU.
    cuda_device: Optional[int]
    weights: int
    workspace: int

    @classmethod
    def of(cls, cuda_device: Optional[int], weights: int, batch_peak: int) -> "Plan":
        """`batch_peak` is the most the tensors of one batch take."""
        return cls(cuda_device, weights, WORKSPACE_MIN_BYTES + batch_peak * WORKSPACE_MARGIN // 100)

    @property
    def device_kind(self) -> str:
        return "cpu" if self.cuda_device is None else "cuda"

    def report(self, owner: InstanceIdentity) -> MemoryReport:
        model = MemoryDomain.host() if self.cuda_device is None else MemoryDomain.cuda(self.cuda_device)
        rows: Tuple[Tuple[str, MemoryDomain, MemoryClass, int], ...] = (
            ("weights", model, MemoryClass.PERSISTENT_WEIGHTS, self.weights),
            ("workspace", model, MemoryClass.TRANSIENT_WORKSPACE, self.workspace),
            ("process", MemoryDomain.host(), MemoryClass.MODEL_SESSION, HOST_PROCESS_BYTES[self.device_kind]),
        )
        if self.cuda_device is not None:
            rows += (("context", model, MemoryClass.MODEL_SESSION, CUDA_CONTEXT_BYTES),)
        return MemoryReport.of(
            MemoryAllocation(f"transformers:{owner.model_id}:{owner.replica_id}:{part}", domain, kind, size)
            for part, domain, kind, size in rows
        )


def check_admission(planned: MemoryReport, admission: Admission) -> None:
    """Refuses a load that needs more than the engine admitted."""
    for domain in {row.domain for row in planned.allocations}:
        needed, admitted = planned.bytes_for_domain(domain), admission.limits.bytes_for_domain(domain)
        if needed > admitted:
            where = domain.kind if domain.device_id is None else f"{domain.kind}:{domain.device_id}"
            raise Failure.resource_exhausted(
                f"the model needs {needed} bytes on {where} and the grant admits {admitted}"
            )
