"""What a model needs, worked out from its files before anything is loaded.

The plan is also the limit: on a GPU, `models` caps PyTorch at the planned
weights and workspace and runs the largest batch once while loading. A model
whose plan is too small fails to load; it never takes memory the engine
promised to another model.

The workspace depends on the tokens in a batch, so it has a step for each of
a few batch sizes. With elastic memory the model starts at the smallest and
the engine moves it between them; without, the largest is the only one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

from kapsl_managed_adapter import (
    Admission,
    ElasticAllocation,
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
# The batch sizes of elastic memory are this, its doubles, and the budget.
SMALLEST_STEP_TOKENS = 2048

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


def step_tokens(batch_tokens: int, elastic: bool) -> List[int]:
    """The batch sizes to plan, ascending. `batch_tokens` is the last."""
    sizes = []
    size = SMALLEST_STEP_TOKENS
    while elastic and size < batch_tokens:
        sizes.append(size)
        size *= 2
    return [*sizes, batch_tokens]


@dataclass(frozen=True, order=True)
class Step:
    """Batches of up to `tokens` tokens, and the workspace they need."""

    tokens: int
    workspace: int


@dataclass(frozen=True)
class Plan:
    """The memory of one loaded model."""

    # None on a CPU.
    cuda_device: Optional[int]
    weights: int
    # Ascending in tokens and in bytes.
    steps: Tuple[Step, ...]

    @classmethod
    def of(cls, cuda_device: Optional[int], weights: int, batch_peaks: Iterable[Tuple[int, int]]) -> "Plan":
        """`batch_peaks` has the tokens of each step, ascending, and the most
        the tensors of one such batch take."""
        steps: List[Step] = []
        workspace = 0
        for tokens, peak in batch_peaks:
            # A step also serves the batches of the steps below it.
            workspace = max(workspace, _workspace(peak))
            if steps and steps[-1].workspace == workspace:
                steps.pop()
            steps.append(Step(tokens, workspace))
        return cls(cuda_device, weights, tuple(steps))

    @property
    def device_kind(self) -> str:
        return "cpu" if self.cuda_device is None else "cuda"

    @property
    def device(self) -> MemoryDomain:
        return MemoryDomain.host() if self.cuda_device is None else MemoryDomain.cuda(self.cuda_device)

    def report(self, owner: InstanceIdentity, step: Step) -> MemoryReport:
        """What the model holds at `step`."""
        rows: Tuple[Tuple[str, MemoryDomain, MemoryClass, int], ...] = (
            ("weights", self.device, MemoryClass.PERSISTENT_WEIGHTS, self.weights),
            ("workspace", self.device, MemoryClass.TRANSIENT_WORKSPACE, step.workspace),
            ("process", MemoryDomain.host(), MemoryClass.MODEL_SESSION, HOST_PROCESS_BYTES[self.device_kind]),
        )
        if self.cuda_device is not None:
            rows += (("context", self.device, MemoryClass.MODEL_SESSION, CUDA_CONTEXT_BYTES),)
        return MemoryReport.of(
            MemoryAllocation(_allocation_id(owner, part), domain, kind, size) for part, domain, kind, size in rows
        )

    def demand(self, owner: InstanceIdentity, held: Step, required: int, wanted: int) -> ElasticAllocation:
        """The workspace, with `required` and `wanted` in tokens per batch."""
        return ElasticAllocation(
            _allocation_id(owner, "workspace"),
            self.device,
            tuple(step.workspace for step in self.steps),
            held=held.workspace,
            required=self._step_for(required).workspace,
            wanted=self._step_for(wanted).workspace,
        )

    def _step_for(self, tokens: int) -> Step:
        return next(step for step in self.steps if step.tokens >= tokens)

    def step_within(self, owner: InstanceIdentity, admission: Admission) -> Step:
        """The largest step the grant has room for."""
        shortfall = None
        for step in reversed(self.steps):
            shortfall = _shortfall(self.report(owner, step), admission)
            if shortfall is None:
                return step
        raise Failure.resource_exhausted(str(shortfall))


def _workspace(batch_peak: int) -> int:
    """What PyTorch takes for a batch whose tensors take `batch_peak`."""
    return WORKSPACE_MIN_BYTES + batch_peak * WORKSPACE_MARGIN // 100


def _allocation_id(owner: InstanceIdentity, part: str) -> str:
    return f"transformers:{owner.model_id}:{owner.replica_id}:{part}"


def check_admission(planned: MemoryReport, admission: Admission) -> None:
    """Refuses a load that needs more than the engine admitted."""
    shortfall = _shortfall(planned, admission)
    if shortfall is not None:
        raise Failure.resource_exhausted(shortfall)


def _shortfall(planned: MemoryReport, admission: Admission) -> Optional[str]:
    for domain in {row.domain for row in planned.allocations}:
        needed, admitted = planned.bytes_for_domain(domain), admission.limits.bytes_for_domain(domain)
        if needed > admitted:
            where = domain.kind if domain.device_id is None else f"{domain.kind}:{domain.device_id}"
            return f"the model needs {needed} bytes on {where} and the grant admits {admitted}"
    return None
