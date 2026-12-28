"""The backend the command loop runs: one model, its memory and its requests."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import gc
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Iterator, List, Mapping, Optional, Sequence, TypeVar

import numpy as np
from kapsl_managed_adapter import (
    MAX_FRAME_BYTES,
    Admission,
    BatchingMode,
    BatchingPolicy,
    Cancellation,
    Descriptor,
    ElasticAllocation,
    Failure,
    Health,
    InferenceRequest,
    Initialize,
    InstanceIdentity,
    ManagedBackend,
    MemoryAllocation,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    Metrics,
    ModelInfo,
    Output,
    Request,
    TensorDtype,
    TensorPacket,
)

from .batcher import Batcher, batch_shapes, feature_length
from .files import ModelFiles
from .identity import BACKEND, CAPABILITIES, FORMATS, MODEL_TYPES, PACK_VERSION, PROFILES, TASKS
from .memory import Plan, Step, check_admission, run_dtype, step_tokens, weight_bytes
from .settings import Settings

MAX_REQUESTS = 256
# The protocol writes a tensor as base64 into one frame, with a little else.
MAX_OUTPUT_BYTES = (MAX_FRAME_BYTES - 4096) // 4 * 3

T = TypeVar("T")


@dataclass(frozen=True)
class Job:
    """A model as it will be loaded."""

    files: ModelFiles
    dtype: str
    max_length: int
    plan: Plan


class TransformersBackend(ManagedBackend):
    def __init__(self, profile: str, started_by: Optional[str] = None) -> None:
        # `profile` is the build these files are, and decides the device.
        # `started_by` is the profile of the pack that started the process
        # when that is another pack: the one that runs this build in its
        # container image. The engine knows the adapter by it.
        self._profile = started_by or profile
        self._device_kind = PROFILES[profile]
        self._owner: Optional[InstanceIdentity] = None
        self._cuda_device: Optional[int] = None
        self._settings = Settings()
        self._elastic = False
        self._task = ""
        self._metadata: Mapping[str, Any] = {}
        # One thread each: PyTorch runs one batch at a time, and a tokenizer
        # takes one call at a time.
        self._model_thread = ThreadPoolExecutor(1, thread_name_prefix="model")
        self._tokenizer_thread = ThreadPoolExecutor(1, thread_name_prefix="tokenizer")
        self._model: Any = None
        self._batcher: Optional[Batcher] = None
        self._plan: Optional[Plan] = None
        # The step of the plan the model has, and the larger one of the two
        # while it moves. Written by the model thread.
        self._held: Optional[Step] = None
        self._broken = ""
        self._requests = 0
        self._failed = 0
        self._tokens = 0
        self._batch_seconds = 0.0

    def descriptor(self) -> Descriptor:
        return Descriptor.for_pack(
            backend=BACKEND,
            profile=self._profile,
            pack_version=PACK_VERSION,
            formats=FORMATS,
            model_types=MODEL_TYPES,
            tasks=TASKS,
            capabilities=CAPABILITIES,
        )

    async def initialize(self, owner: InstanceIdentity, config: Initialize) -> None:
        if (config.backend, config.profile, config.pack_version) != (BACKEND, self._profile, PACK_VERSION):
            raise Failure.invalid_argument(f"this adapter is {BACKEND}/{self._profile} {PACK_VERSION}")
        if len(config.devices) != 1 or config.devices[0].kind != self._device_kind:
            raise Failure.invalid_argument(f"the {self._profile} profile runs on one {self._device_kind} device")
        if isinstance(config.kv_connection, dict) and config.kv_connection.get("live_resize"):
            raise Failure.unsupported("an embedding, classification or rerank model has no KV cache to resize")
        settings = Settings.parse(config.options)
        task = config.manifest.get("task")
        if task not in TASKS:
            raise Failure.invalid_argument(f"the package's task is {task!r}; this backend serves {', '.join(TASKS)}")
        if settings.normalize is not None and task != "embed":
            raise Failure.invalid_argument(f"pack settings: normalize is for `embed`, and the task is `{task}`")
        metadata = (config.manifest.get("metadata") or {}).get(task) or {}
        if not isinstance(metadata, dict):
            raise Failure.invalid_argument(f"metadata.{task} must be an object")
        self._owner = owner
        self._cuda_device = config.devices[0].device_id if self._device_kind == "cuda" else None
        self._settings, self._task, self._metadata = settings, task, metadata
        self._elastic = config.elastic_memory

    # Loading

    def _prepare(self, model_path: str) -> Job:
        """Reads the model's files. Allocates nothing."""
        files = ModelFiles.find(model_path)
        from . import models

        dtype = run_dtype(files, self._settings.dtype, self._device_kind)
        weights = weight_bytes(files, dtype)
        empty = models.build_empty(files, self._task, dtype)
        max_length = models.length_limit(empty, self._settings.max_length)
        sizes = step_tokens(self._settings.batch_tokens(self._device_kind, max_length), self._elastic)
        peaks = [(tokens, models.batch_peak(empty, batch_shapes(tokens, max_length))) for tokens in sizes]
        return Job(files, dtype, max_length, Plan.of(self._cuda_device, weights, peaks))

    async def planned_memory(self, model_path: str) -> MemoryReport:
        plan = (await self._on(self._model_thread, self._prepare, model_path)).plan
        return plan.report(self._identity(), plan.steps[0])

    async def load(self, model_path: str, admission: Admission) -> None:
        job = await self._on(self._model_thread, self._prepare, model_path)
        smallest, largest = job.plan.steps[0], job.plan.steps[-1]
        check_admission(job.plan.report(self._identity(), smallest), admission)
        # Reported from here on, so a load that fails half way is too.
        self._plan, self._held = job.plan, smallest
        try:
            self._model = await self._on(self._model_thread, self._load, job)
        except BaseException as error:
            _forget_frames(error)
            await self._on(self._model_thread, self._release)
            self._plan = self._held = None
            raise
        self._batcher = Batcher(self._forward, self._model_thread, smallest.tokens, largest.tokens)

    def _load(self, job: Job) -> Any:
        import torch

        from . import models

        device = "cpu"
        if self._cuda_device is not None:
            device = f"cuda:{self._cuda_device}"
            if not torch.cuda.is_available() or self._cuda_device >= torch.cuda.device_count():
                raise Failure.backend_error(f"PyTorch {torch.__version__} finds no CUDA device {self._cuda_device}")
        smallest = job.plan.steps[0]
        self._limit_pytorch(job.plan.weights + smallest.workspace)
        options = models.LoadOptions(
            task=self._task,
            device=device,
            dtype=job.dtype,
            max_length=job.max_length,
            max_length_is_set=self._settings.max_length is not None,
            metadata=self._metadata,
            normalize=self._settings.normalize,
        )
        with self._torch_errors():
            model = models.load_model(job.files, options)
            model.warm_up(batch_shapes(smallest.tokens, model.max_length))
        return model

    def _release(self) -> None:
        self._model = None
        gc.collect()
        self._empty_cache()

    def _limit_pytorch(self, size: int) -> None:
        """From here PyTorch fails an allocation above `size` bytes in all."""
        if self._cuda_device is not None:
            import torch

            total = torch.cuda.get_device_properties(self._cuda_device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(size / total, 1.0), self._cuda_device)

    def _empty_cache(self) -> int:
        """Gives the GPU memory that no tensor uses back. Returns the bytes
        PyTorch keeps."""
        torch = sys.modules.get("torch")
        if torch is None or self._cuda_device is None or not torch.cuda.is_initialized():
            return 0
        torch.cuda.empty_cache()
        return torch.cuda.memory_reserved(self._cuda_device)

    async def unload(self) -> None:
        self._batcher = None
        await self._on(self._model_thread, self._release)
        self._plan = self._held = None

    async def shutdown(self) -> None:
        self._batcher = None
        # A load that cannot be interrupted may still hold the thread, and
        # the process is about to end.
        self._model_thread.shutdown(wait=False, cancel_futures=True)
        self._tokenizer_thread.shutdown(wait=False, cancel_futures=True)
        self._model = self._plan = self._held = None

    # Elastic memory

    async def memory_demand(self) -> Sequence[ElasticAllocation]:
        plan, batcher, held = self._plan, self._batcher, self._held
        assert plan is not None and batcher is not None and held is not None, "the loop asks for a loaded model only"
        return [plan.demand(self._identity(), held, *batcher.demand())]

    async def resize_memory(self, admission: Admission) -> MemoryReport:
        plan, batcher, held = self._plan, self._batcher, self._held
        assert plan is not None and batcher is not None and held is not None, "the loop resizes a loaded model only"
        step = plan.step_within(self._identity(), admission)
        if step != held:
            # Batches are smaller at once, and larger only after the try.
            batcher.set_budget(min(step, held).tokens)
            try:
                await self._on(self._model_thread, self._resize, step)
                held = step
            finally:
                batcher.set_budget(held.tokens)
        return plan.report(self._identity(), held)

    def _resize(self, step: Step) -> None:
        """Moves the model to `step`, or leaves it where it was. Runs on the
        model thread, so never during a batch."""
        plan, model, before = self._plan, self._model, self._held
        assert plan is not None and before is not None
        self._held = max(step, before)
        try:
            with self._torch_errors():
                self._limit_pytorch(plan.weights + step.workspace)
                if step > before:
                    model.try_batches(batch_shapes(step.tokens, model.max_length))
                elif (kept := self._empty_cache()) > plan.weights + step.workspace:
                    raise Failure.resource_exhausted(f"PyTorch still holds {kept} bytes with no batch running")
        except BaseException as error:
            _forget_frames(error)
            if not self._broken:
                self._limit_pytorch(plan.weights + before.workspace)
                self._empty_cache()
            self._held = before
            raise
        self._held = step

    # Requests

    def _items(self, request: InferenceRequest) -> List[Any]:
        """The texts of a request, in the shape the task takes."""
        tensors = [request.input] + [extra.tensor for extra in request.additional_inputs]
        if self._task == "embed":
            items = [_text(tensor) if tensor.dtype is TensorDtype.UTF8 else _token_ids(tensor) for tensor in tensors]
        elif self._task == "classify":
            items = [_text(tensor) for tensor in tensors]
        else:
            query, *documents = [_text(tensor) for tensor in tensors]
            items = [(query, document) for document in documents]
            if not items:
                raise Failure.invalid_argument("a rerank request needs a query and at least one document")
        return items

    async def planned_request_memory(self, request: Request) -> MemoryReport:
        """The request and its answer. The model's workspace is in its own plan."""
        tensors = request.tensors()
        texts = [tensors.input] + [extra.tensor for extra in tensors.additional_inputs]
        answer = len(texts) * getattr(self._model, "width", 0) * 4
        return MemoryReport.of(
            [
                MemoryAllocation(
                    f"{BACKEND}:{self._identity().model_id}:{self._identity().replica_id}:request:{request.request_id}",
                    MemoryDomain.host(),
                    MemoryClass.REQUEST_TRANSIENT,
                    sum(len(text.data) for text in texts) + answer,
                )
            ]
        )

    async def infer(self, request: Request, admission: Admission, cancel: Cancellation) -> Output:
        model, batcher = self._model, self._batcher
        if model is None or batcher is None:
            raise Failure.not_ready("no model is loaded")
        if self._broken:
            raise Failure.backend_error(self._broken)
        self._requests += 1
        try:
            items = self._items(request.tensors())
            if len(items) * model.width * 4 > MAX_OUTPUT_BYTES:
                raise Failure.invalid_argument(
                    f"the answer for {len(items)} texts does not fit in one message; send at most "
                    f"{MAX_OUTPUT_BYTES // (model.width * 4)} at a time"
                )
            texts = await self._on(self._tokenizer_thread, model.tokenize, items, cancel)
            rows = await batcher.run(texts, cancel)
            if not np.isfinite(rows).all():
                raise Failure.backend_error(
                    "the model's output is not finite; if it runs in float16, set the pack setting dtype to float32"
                )
        except BaseException:
            self._failed += 1
            raise
        self._tokens += sum(feature_length(text) for text in texts)
        shape = (len(items),) if self._task == "rerank" else (len(items), model.width)
        return TensorPacket(shape, TensorDtype.FLOAT32, rows.astype("<f4").tobytes())

    def _forward(self, batch: Sequence[Any]) -> np.ndarray:
        started = time.monotonic()
        with self._torch_errors():
            rows = self._model.forward(batch)
        self._batch_seconds = time.monotonic() - started
        return rows

    # Reports

    async def actual_memory(self) -> MemoryReport:
        """All that is planned for the step the model has. What PyTorch holds
        between batches is less, but the next batch takes it again."""
        plan, held = self._plan, self._held
        return MemoryReport() if plan is None or held is None else plan.report(self._identity(), held)

    async def metrics(self) -> Metrics:
        plan, held, batcher = self._plan, self._held, self._batcher
        return Metrics(
            inference_time=self._batch_seconds,
            memory_usage=0 if plan is None or held is None else plan.weights + held.workspace,
            batch_size=0 if batcher is None else batcher.last_batch_size,
            queue_depth=0 if batcher is None else batcher.waiting,
            error_rate=self._failed / self._requests if self._requests else 0.0,
            prompt_tokens_total=self._tokens,
            engine_health=2 if self._broken else 0,
        )

    async def model_info(self) -> ModelInfo:
        model = self._model
        if model is None:
            raise Failure.not_ready("no model is loaded")
        return ModelInfo(
            # `text` as a string is how the engine knows to send text.
            input_names=("text",),
            output_names=(model.output,),
            input_shapes=((-1,),),
            output_shapes=((-1,),) if self._task == "rerank" else ((-1, model.width),),
            input_dtypes=(TensorDtype.UTF8.value,),
            output_dtypes=(TensorDtype.FLOAT32.value,),
            framework="pytorch",
            peak_concurrency=MAX_REQUESTS,
        )

    def batching_policy(self) -> BatchingPolicy:
        return BatchingPolicy(BatchingMode.CONTINUOUS, max_requests=MAX_REQUESTS)

    async def health(self) -> Health:
        return Health(not self._broken, self._broken)

    # Helpers

    @contextlib.contextmanager
    def _torch_errors(self) -> Iterator[None]:
        """Gives PyTorch's errors the codes the engine acts on."""
        import torch

        try:
            yield
        except torch.OutOfMemoryError as error:
            raise Failure.resource_exhausted(
                f"the model needs more GPU memory than was planned for it; a lower max_batch_tokens may fit ({error})"
            ) from error
        except torch.cuda.AcceleratorError as error:
            # CUDA refuses every later call of a process after this.
            self._broken = f"the GPU failed: {error}"
            raise Failure.backend_error(self._broken) from error
        except (MemoryError, RuntimeError) as error:
            if isinstance(error, MemoryError) or "can't allocate memory" in str(error):
                raise Failure.resource_exhausted(f"the host is out of memory: {error}") from error
            raise

    def _identity(self) -> InstanceIdentity:
        assert self._owner is not None, "the loop calls initialize first"
        return self._owner

    @staticmethod
    async def _on(thread: ThreadPoolExecutor, call: Callable[..., T], *arguments: Any) -> T:
        return await asyncio.get_running_loop().run_in_executor(thread, functools.partial(call, *arguments))


def _text(tensor: TensorPacket) -> str:
    if tensor.dtype is not TensorDtype.UTF8:
        raise Failure.invalid_argument(f"the input must be text, not a {tensor.dtype.value} tensor")
    try:
        return tensor.text()
    except UnicodeDecodeError as error:
        raise Failure.invalid_argument(f"the input is not UTF-8: {error}") from None


def _token_ids(tensor: TensorPacket) -> np.ndarray:
    dtypes = {TensorDtype.INT32: "<i4", TensorDtype.INT64: "<i8"}
    # One text per tensor, with or without a batch dimension of one.
    if tensor.dtype not in dtypes or len(tensor.shape) != 1 and tensor.shape[:-1] != (1,):
        raise Failure.invalid_argument(
            f"an input must be text or a list of token IDs, not {tensor.dtype.value} {list(tensor.shape)}"
        )
    return np.frombuffer(tensor.data, dtypes[tensor.dtype])


def _forget_frames(error: Optional[BaseException]) -> None:
    """Drops the local variables an error keeps alive: a failed load's hold
    the model, and its memory is to be free when the load has failed."""
    while error is not None:
        traceback.clear_frames(error.__traceback__)
        error = error.__cause__ or error.__context__
