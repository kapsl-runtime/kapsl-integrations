"""The loop's bookkeeping: the lifecycle phase, recent command ids and the
requests that are running or finished."""

from __future__ import annotations

import asyncio
import collections
import enum
from typing import Deque, Dict, List, Sequence, Set, Tuple

from .backend import Cancellation
from .protocol import Failure, Method

# How many recent command ids and finished request ids are remembered. A
# reused id within this window is refused; the engine issues fresh ids, so
# the window only bounds memory in a long-running adapter.
ID_WINDOW = 1 << 16

# The methods that need a loaded model.
_LOADED_ONLY = (Method.INFER, Method.INFER_BATCH, Method.INFER_STREAM, Method.RESIZE_MEMORY)


class Phase(enum.Enum):
    CREATED = "created"
    INITIALIZING = "initializing"
    INITIALIZED = "initialized"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    SHUTTING_DOWN = "shutting_down"


class Lifecycle:
    def __init__(self) -> None:
        self.phase = Phase.CREATED

    @property
    def loaded(self) -> bool:
        return self.phase is Phase.LOADED

    def begin(self, method: Method) -> None:
        """Checks `method` against the phase, raising the failure to answer
        with. `initialize`, `load` and `unload` move to their in-progress
        phase; `finish` ends it."""
        phase = self.phase
        if method is Method.DESCRIBE:
            return
        if phase is Phase.SHUTTING_DOWN:
            raise Failure.not_ready("the backend is shutting down")
        if method is Method.INITIALIZE:
            if phase is Phase.CREATED:
                self.phase = Phase.INITIALIZING
                return
            if phase is Phase.INITIALIZING:
                raise Failure.not_ready("initialize is already running")
            raise Failure.invalid_argument("the backend is already initialized")
        if phase in (Phase.CREATED, Phase.INITIALIZING):
            raise Failure.not_ready("the backend is not initialized")
        if method is Method.LOAD:
            if phase is Phase.INITIALIZED:
                self.phase = Phase.LOADING
                return
            if phase is Phase.LOADING:
                raise Failure.invalid_argument("a model is already loading")
            if phase is Phase.LOADED:
                raise Failure.invalid_argument("a model is already loaded")
            raise Failure.not_ready("the model is unloading")
        if method in _LOADED_ONLY:
            if phase is Phase.LOADED:
                return
            if phase is Phase.LOADING:
                raise Failure.not_ready("the model is still loading")
            raise Failure.not_ready("no model is loaded")
        if method is Method.UNLOAD:
            if phase is Phase.LOADED:
                self.phase = Phase.UNLOADING
                return
            if phase is Phase.LOADING:
                raise Failure.not_ready("the model is still loading")
            if phase is Phase.UNLOADING:
                raise Failure.invalid_argument("the model is already unloading")
            raise Failure.invalid_argument("no model is loaded")
        # Planned memory, reports, health, cancel and KV reports work in
        # every phase after initialize.

    def finish(self, method: Method, succeeded: bool) -> None:
        """Ends the in-progress phase `begin` entered for `method`. A failed
        unload leaves the model loaded: a failure never reports memory as
        released."""
        if method is Method.INITIALIZE and self.phase is Phase.INITIALIZING:
            self.phase = Phase.INITIALIZED if succeeded else Phase.CREATED
        elif method is Method.LOAD and self.phase is Phase.LOADING:
            self.phase = Phase.LOADED if succeeded else Phase.INITIALIZED
        elif method is Method.UNLOAD and self.phase is Phase.UNLOADING:
            self.phase = Phase.INITIALIZED if succeeded else Phase.LOADED

    def shut_down(self) -> None:
        self.phase = Phase.SHUTTING_DOWN


class IdWindow:
    """A set of recent ids with a bounded memory."""

    def __init__(self, capacity: int) -> None:
        self._ids: Set[int] = set()
        self._order: Deque[int] = collections.deque()
        self._capacity = capacity

    def insert(self, value: int) -> bool:
        """False when `value` is already in the window."""
        if value in self._ids:
            return False
        self._ids.add(value)
        self._order.append(value)
        if len(self._order) > self._capacity:
            self._ids.discard(self._order.popleft())
        return True

    def __contains__(self, value: int) -> bool:
        return value in self._ids


class Requests:
    """Requests by engine-issued id. Used on the loop's thread only."""

    def __init__(self) -> None:
        self._live: Dict[int, Tuple[Cancellation, asyncio.Event]] = {}
        self._finished = IdWindow(ID_WINDOW)
        # Set while no request is running.
        self.idle = asyncio.Event()
        self.idle.set()

    def start(self, ids: Sequence[int]) -> Tuple[List[Cancellation], asyncio.Event]:
        """Registers the requests of one dispatch. Their shared `done` event
        is set after their terminal responses were sent."""
        seen: Set[int] = set()
        for request_id in ids:
            if request_id in seen or request_id in self._live or request_id in self._finished:
                raise Failure.invalid_argument(f"request id {request_id} was already used")
            seen.add(request_id)
        done = asyncio.Event()
        cancels = []
        for request_id in ids:
            cancel = Cancellation()
            self._live[request_id] = (cancel, done)
            cancels.append(cancel)
        self.idle.clear()
        return cancels, done

    def finish(self, ids: Sequence[int], done: asyncio.Event) -> None:
        for request_id in ids:
            self._live.pop(request_id, None)
            self._finished.insert(request_id)
        done.set()
        if not self._live:
            self.idle.set()

    def cancel(self, ids: Sequence[int]) -> List[asyncio.Event]:
        """Cancels the named requests. Fails, cancelling nothing, when an id
        is neither running nor finished. Returns the events of the running
        ones."""
        for request_id in ids:
            if request_id not in self._live and request_id not in self._finished:
                raise Failure.invalid_argument(f"request id {request_id} is not known")
        waiting = []
        for request_id in ids:
            live = self._live.get(request_id)
            if live is not None:
                live[0].cancel()
                waiting.append(live[1])
        return waiting

    def cancel_all(self) -> None:
        for cancel, _ in self._live.values():
            cancel.cancel()
