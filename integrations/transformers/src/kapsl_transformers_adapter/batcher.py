"""Groups the texts of all waiting requests into batches for the model.

The engine hands every request over on its own. While a batch runs, the
texts of new requests wait here, so the next batch is as full as the load
allows and a lone request never waits for company.

A batch is padded to its longest text, so texts of similar length go
together, and `count * longest` stays within the token budget. The oldest
waiting text is always in the next batch, so none waits forever.

What a batch costs follows its tokens, and in some models (DeBERTa) also the
number of texts. `batch_shapes` gives the largest ones, for the memory plan.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from kapsl_managed_adapter import Cancellation

# One tokenized text: the token lists the model takes, by name.
Features = dict

MAX_BATCH_TEXTS = 256


def batch_shapes(max_batch_tokens: int, max_length: int) -> List[Tuple[int, int]]:
    """The batches that need the most memory, as (texts, tokens per text): as
    few texts as fill the budget, and as many. For a fixed number of tokens
    the cost grows with the length or with the number of texts, so no batch
    in between needs more than both."""
    few = (min(max_batch_tokens // max_length, MAX_BATCH_TEXTS), max_length)
    short = min(max(max_batch_tokens // MAX_BATCH_TEXTS, 1), max_length)
    many = (min(max_batch_tokens // short, MAX_BATCH_TEXTS), short)
    return [few] if few == many else [few, many]


def feature_length(features: Features) -> int:
    return len(features["input_ids"])


class _Work:
    """One request's texts."""

    def __init__(self, count: int, done: "asyncio.Future[None]") -> None:
        self.rows: List[Optional[np.ndarray]] = [None] * count
        self.missing = count
        self.done = done


@dataclass(frozen=True)
class _Item:
    work: _Work
    index: int
    features: Features
    length: int


class Batcher:
    """`forward` runs one batch on `executor` and returns a row per text."""

    def __init__(
        self, forward: Callable[[List[Features]], np.ndarray], executor: Executor, max_batch_tokens: int
    ) -> None:
        self._forward = forward
        self._executor = executor
        self._max_batch_tokens = max_batch_tokens
        self._waiting: List[_Item] = []
        self._running: List[_Item] = []
        self._batch_ended = asyncio.Event()
        self._task: Optional["asyncio.Task[None]"] = None
        self.last_batch_size = 0

    @property
    def waiting(self) -> int:
        return len(self._waiting)

    async def run(self, texts: Sequence[Features], cancel: Cancellation) -> np.ndarray:
        """A row per text, in order."""
        cancel.raise_if_cancelled()
        work = _Work(len(texts), asyncio.get_running_loop().create_future())
        self._waiting.extend(
            _Item(work, index, features, feature_length(features)) for index, features in enumerate(texts)
        )
        if self._task is None:
            self._task = asyncio.ensure_future(self._drain())
        try:
            await cancel.until_cancelled(asyncio.shield(work.done))
        except BaseException:
            self._drop(work)
            # A batch cannot be interrupted. The request has ended only when
            # the batch with its last text has.
            while any(item.work is work for item in self._running):
                await self._batch_ended.wait()
            raise
        return np.stack([row for row in work.rows if row is not None])

    def _drop(self, work: _Work) -> None:
        self._waiting = [item for item in self._waiting if item.work is not work]
        # Nobody reads the outcome any more.
        work.done.cancel()

    async def _drain(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._waiting:
                batch = self._take()
                self._running = batch
                self._batch_ended.clear()
                self.last_batch_size = len(batch)
                try:
                    rows = await loop.run_in_executor(self._executor, self._forward, [item.features for item in batch])
                    for item, row in zip(batch, rows):
                        self._finish(item, row)
                except Exception as error:  # noqa: BLE001 - every request in the batch gets it
                    for item in batch:
                        if not item.work.done.done():
                            self._waiting = [other for other in self._waiting if other.work is not item.work]
                            item.work.done.set_exception(error)
                finally:
                    self._running = []
                    self._batch_ended.set()
        finally:
            self._task = None

    @staticmethod
    def _finish(item: _Item, row: np.ndarray) -> None:
        work = item.work
        work.rows[item.index] = row
        work.missing -= 1
        if work.missing == 0 and not work.done.done():
            work.done.set_result(None)

    def _take(self) -> List[_Item]:
        """The oldest waiting text, then shorter ones from the longest down,
        which add no padding to it, then longer ones while they fit."""
        oldest, others = self._waiting[0], self._waiting[1:]
        batch, longest = [oldest], oldest.length
        for item in sorted((item for item in others if item.length <= longest), key=lambda item: -item.length):
            if len(batch) == MAX_BATCH_TEXTS or (len(batch) + 1) * longest > self._max_batch_tokens:
                break
            batch.append(item)
        for item in sorted((item for item in others if item.length > oldest.length), key=lambda item: item.length):
            if len(batch) == MAX_BATCH_TEXTS or (len(batch) + 1) * item.length > self._max_batch_tokens:
                break
            batch.append(item)
        taken = {id(item) for item in batch}
        self._waiting = [item for item in self._waiting if id(item) not in taken]
        return batch

