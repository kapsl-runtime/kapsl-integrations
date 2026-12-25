"""Groups the texts of all waiting requests into batches for the model.

The engine hands every request over on its own. While a batch runs, the
texts of new requests wait here, so the next batch is as full as the load
allows and a lone request never waits for company.

A batch is padded to its longest text, so texts of similar length go
together, and `count * longest` stays within the token budget. The oldest
waiting text is always in the next batch, so none waits forever.

With elastic memory the budget changes between batches, and can be below the
longest text the model takes. A text above it waits for a larger budget while
shorter ones pass it, and fails when none comes in time.

What a batch costs follows its tokens, and in some models (DeBERTa) also the
number of texts. `batch_shapes` gives the largest ones, for the memory plan.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from kapsl_managed_adapter import Cancellation, Failure

# One tokenized text: the token lists the model takes, by name.
Features = dict

MAX_BATCH_TEXTS = 256
# How long a text above the budget waits for a larger one, in seconds.
GROWTH_TIMEOUT = 30.0


def batch_shapes(max_batch_tokens: int, max_length: int) -> List[Tuple[int, int]]:
    """The batches that need the most memory, as (texts, tokens per text): as
    few texts as fill the budget, and as many. For a fixed number of tokens
    the cost grows with the length or with the number of texts, so no batch
    in between needs more than both."""
    max_length = min(max_length, max_batch_tokens)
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
        # Runs while one of the texts is above the budget.
        self.growth_timer: Optional[asyncio.TimerHandle] = None


@dataclass(frozen=True)
class _Item:
    work: _Work
    index: int
    features: Features
    length: int


class Batcher:
    """`forward` runs one batch on `executor` and returns a row per text.
    Batches have up to `budget` tokens, which `set_budget` can raise to
    `largest_budget`. No text is longer than that."""

    def __init__(
        self,
        forward: Callable[[List[Features]], np.ndarray],
        executor: Executor,
        budget: int,
        largest_budget: int,
    ) -> None:
        self._forward = forward
        self._executor = executor
        self._budget = budget
        self._largest_budget = largest_budget
        self._waiting: List[_Item] = []
        self._running: List[_Item] = []
        # The tokens the running batch, and the largest one since the last
        # `demand`, would have with the largest budget.
        self._running_wanted = 0
        self._wanted = 0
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
        self._time_growth(work)
        self._start()
        try:
            await cancel.until_cancelled(asyncio.shield(work.done))
        except BaseException:
            self._drop(work)
            # Nobody reads the outcome any more.
            work.done.cancel()
            # A batch cannot be interrupted. The request has ended only when
            # the batch with its last text has.
            while any(item.work is work for item in self._running):
                await self._batch_ended.wait()
            raise
        return np.stack([row for row in work.rows if row is not None])

    def set_budget(self, tokens: int) -> None:
        """Counts from the next batch on."""
        self._budget = tokens
        for work in {item.work for item in self._waiting}:
            self._time_growth(work)
        self._start()

    def demand(self) -> Tuple[int, int]:
        """In tokens per batch: what the longest waiting text needs, and what
        the work since the last call could have used."""
        required = max((item.length for item in self._waiting), default=0)
        wanted = max(required, self._wanted, _tokens(self._select(self._largest_budget)))
        self._wanted = self._running_wanted
        return required, wanted

    def _time_growth(self, work: _Work) -> None:
        """Starts or stops the time `work` has for a larger budget."""
        above = any(item.work is work and item.length > self._budget for item in self._waiting)
        if above and work.growth_timer is None:
            work.growth_timer = asyncio.get_running_loop().call_later(GROWTH_TIMEOUT, self._give_up, work)
        elif not above and work.growth_timer is not None:
            work.growth_timer.cancel()
            work.growth_timer = None

    def _give_up(self, work: _Work) -> None:
        longest = max(item.length for item in self._waiting if item.work is work)
        self._fail(
            work,
            Failure.resource_exhausted(
                f"a text has {longest} tokens and the model has memory for {self._budget} at the moment; it got no "
                f"more within {GROWTH_TIMEOUT:g} s, so try again later or send shorter texts"
            ),
        )

    def _fail(self, work: _Work, error: Exception) -> None:
        self._drop(work)
        if not work.done.done():
            work.done.set_exception(error)

    def _drop(self, work: _Work) -> None:
        self._waiting = [item for item in self._waiting if item.work is not work]
        if work.growth_timer is not None:
            work.growth_timer.cancel()

    def _start(self) -> None:
        if self._task is None:
            self._task = asyncio.ensure_future(self._drain())

    async def _drain(self) -> None:
        """Runs batches until no waiting text fits the budget."""
        loop = asyncio.get_running_loop()
        try:
            while True:
                batch = self._take()
                if not batch:
                    break
                self._running = batch
                self._batch_ended.clear()
                self.last_batch_size = len(batch)
                try:
                    rows = await loop.run_in_executor(self._executor, self._forward, [item.features for item in batch])
                    for item, row in zip(batch, rows):
                        self._finish(item, row)
                except Exception as error:  # noqa: BLE001 - every request in the batch gets it
                    for item in batch:
                        self._fail(item.work, error)
                finally:
                    self._running = []
                    self._running_wanted = 0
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
        """The next batch. Empty when no waiting text fits the budget."""
        batch = self._select(self._largest_budget)
        wanted = _tokens(batch)
        if wanted > self._budget:
            batch = self._select(self._budget)
        self._running_wanted = wanted if batch else 0
        self._wanted = max(self._wanted, self._running_wanted)
        taken = {id(item) for item in batch}
        self._waiting = [item for item in self._waiting if id(item) not in taken]
        return batch

    def _select(self, budget: int) -> List[_Item]:
        """The oldest waiting text that fits, then shorter ones from the
        longest down, which add no padding to it, then longer ones while they
        fit."""
        fitting = [item for item in self._waiting if item.length <= budget]
        if not fitting:
            return []
        oldest, others = fitting[0], fitting[1:]
        batch, longest = [oldest], oldest.length
        for item in sorted((item for item in others if item.length <= longest), key=lambda item: -item.length):
            if len(batch) == MAX_BATCH_TEXTS or (len(batch) + 1) * longest > budget:
                break
            batch.append(item)
        for item in sorted((item for item in others if item.length > oldest.length), key=lambda item: item.length):
            if len(batch) == MAX_BATCH_TEXTS or (len(batch) + 1) * item.length > budget:
                break
            batch.append(item)
        return batch


def _tokens(batch: List[_Item]) -> int:
    """What `batch` takes of a budget, padding included."""
    return len(batch) * max((item.length for item in batch), default=0)
