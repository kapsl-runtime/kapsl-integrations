"""Writing response frames, and the sink a streamed request writes to."""

from __future__ import annotations

import sys
import threading
from typing import Any, BinaryIO, Mapping, Optional

from .openai import OpenAiChunk, OpenAiWireRequest, OpenAiWireResponseHead
from .protocol import Failure, FrameTooLarge, InstanceIdentity, Output, Request, Response, encode_frame
from .tensor import TensorPacket


def log(message: str) -> None:
    print(f"managed adapter: {message}", file=sys.stderr, flush=True)


class Out:
    """Writes whole frames, one at a time. The owner is bound by the first
    valid command."""

    def __init__(self, writer: BinaryIO) -> None:
        self._writer = writer
        self._lock = threading.Lock()
        self._owner: Optional[InstanceIdentity] = None
        self._closed = False

    def bind(self, owner: InstanceIdentity) -> None:
        if self._owner is None:
            self._owner = owner

    def close(self) -> None:
        """Later frames are dropped."""
        with self._lock:
            self._closed = True

    def send(self, command_id: int, body: Mapping[str, Any]) -> None:
        """Raises FrameTooLarge, TypeError or ValueError for a body that
        cannot be framed; nothing is written then."""
        owner = self._owner
        if owner is None:
            log(f"dropped response {command_id}: no owner is bound")
            return
        self.send_to(owner, command_id, body)

    def send_to(self, owner: InstanceIdentity, command_id: int, body: Mapping[str, Any]) -> None:
        frame = encode_frame(owner, command_id, body)
        with self._lock:
            if self._closed:
                return
            try:
                self._writer.write(frame)
                self._writer.flush()
            except (OSError, ValueError) as error:
                # The engine reads stdout until it stops the process; a failed
                # write means it is gone, and closing stdin will follow.
                log(f"cannot write response {command_id}: {error}")

    def reply(self, command_id: int, body: Mapping[str, Any], owner: Optional[InstanceIdentity] = None) -> None:
        """Sends a command's last response. A body that cannot be framed is
        replaced by an error, so the command is always answered."""
        target = owner or self._owner
        if target is None:
            log(f"dropped response {command_id}: no owner is bound")
            return
        try:
            self.send_to(target, command_id, body)
        except FrameTooLarge as error:
            self.send_to(target, command_id, Response.error(Failure.resource_exhausted(str(error))))
        except (TypeError, ValueError, RecursionError) as error:
            self.send_to(
                target,
                command_id,
                Response.error(Failure.backend_error(f"the response cannot be written as JSON: {error}")),
            )


class StreamSink:
    """Where a streamed request's outputs go.

    The loop numbers the chunks from zero and sends the end event once the
    backend's `infer_stream` returns or raises. `send` may be called from
    any thread. It blocks while the engine is not reading.

    A tensor request streams TensorPacket values. An OpenAI wire request
    streams one OpenAiWireResponseHead and then OpenAiChunk values.
    """

    def __init__(self, out: Out, command_id: int, request: Request) -> None:
        self._out = out
        self._command_id = command_id
        self._request_id = request.request_id
        self._openai = isinstance(request.input, OpenAiWireRequest)
        self._lock = threading.Lock()
        self._next = 0
        self._closed = False
        self._head_seen = False

    @property
    def request_id(self) -> int:
        return self._request_id

    @property
    def sent(self) -> int:
        """How many chunks were sent."""
        with self._lock:
            return self._next

    def send(self, output: Output) -> None:
        """Sends the next chunk. Raises a `backend_error` failure for an
        output of the wrong kind, or once the stream has ended."""
        with self._lock:
            if self._closed:
                raise Failure.backend_error(f"stream {self._request_id} has already ended")
            head = self._check(output)
            try:
                self._out.send(self._command_id, Response.stream_chunk(self._request_id, self._next, output))
            except FrameTooLarge as error:
                raise Failure.resource_exhausted(str(error)) from None
            except (TypeError, ValueError, RecursionError) as error:
                raise Failure.backend_error(f"the chunk cannot be written as JSON: {error}") from None
            self._next += 1
            self._head_seen = self._head_seen or head

    def _check(self, output: Output) -> bool:
        """Whether `output` is the stream's head. Raises for a wrong kind."""
        try:
            if not self._openai:
                if not isinstance(output, TensorPacket):
                    raise ValueError(f"a tensor stream sends TensorPacket values, not {type(output).__name__}")
                output.validate()
                return False
            if not self._head_seen:
                if not isinstance(output, OpenAiWireResponseHead):
                    raise ValueError(
                        f"an OpenAI stream starts with its OpenAiWireResponseHead, not {type(output).__name__}"
                    )
                output.validate()
                return True
            if not isinstance(output, OpenAiChunk) or not isinstance(output.data, (bytes, bytearray)):
                raise ValueError(
                    f"after its head an OpenAI stream sends OpenAiChunk values, not {type(output).__name__}"
                )
            return False
        except ValueError as error:
            raise Failure.backend_error(str(error)) from None

    def finish(self, failure: Optional[Failure]) -> None:
        """Called by the loop: closes the stream and sends its end event.
        Both happen under the sink's lock, so no chunk can follow the end."""
        with self._lock:
            self._closed = True
            if failure is None and self._openai and not self._head_seen:
                failure = Failure.backend_error("the OpenAI stream ended without its response head")
            self._out.reply(self._command_id, Response.stream_end(self._request_id, self._next, failure))
