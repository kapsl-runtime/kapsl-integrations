"""Strict readers for decoded JSON values.

The Rust side of the protocol reads frames with serde, which refuses a
wrong type, a number outside its integer range and (for the protocol's own
messages) an unknown field. These helpers make the same checks.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, TypeVar

T = TypeVar("T")

U8 = (1 << 8) - 1
U16 = (1 << 16) - 1
U32 = (1 << 32) - 1
U64 = (1 << 64) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


class ProtocolError(Exception):
    """A frame that is not a well-formed kapsl-managed-v1 message."""


def obj(value: Any, what: str, allowed: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """`value` as an object. With `allowed`, any other key is an error."""
    if not isinstance(value, dict):
        raise ProtocolError(f"{what} must be an object")
    if allowed is not None:
        unknown = sorted(set(value) - set(allowed))
        if unknown:
            raise ProtocolError(f"{what} has the unknown field `{unknown[0]}`")
    return value


def field(source: Dict[str, Any], key: str, what: str) -> Any:
    if key not in source:
        raise ProtocolError(f"{what} is missing `{key}`")
    return source[key]


def string(value: Any, what: str) -> str:
    if not isinstance(value, str):
        raise ProtocolError(f"{what} must be a string")
    return value


def boolean(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ProtocolError(f"{what} must be true or false")
    return value


def integer(value: Any, what: str, minimum: int, maximum: int) -> int:
    # bool is an int in Python; JSON true is not a number.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProtocolError(f"{what} must be an integer")
    if not minimum <= value <= maximum:
        raise ProtocolError(f"{what} is out of range")
    return value


def uint(value: Any, what: str, maximum: int = U64) -> int:
    return integer(value, what, 0, maximum)


def number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{what} must be a number")
    return float(value)


def array(value: Any, what: str) -> List[Any]:
    if not isinstance(value, list):
        raise ProtocolError(f"{what} must be an array")
    return value


def optional(value: Any, reader: Callable[[Any, str], T], what: str) -> Optional[T]:
    return None if value is None else reader(value, what)


def byte_array(value: Any, what: str) -> bytes:
    """Bytes sent as an array of numbers, serde's encoding of `Vec<u8>`."""
    items = array(value, what)
    for item in items:
        if isinstance(item, bool) or not isinstance(item, int) or not 0 <= item <= U8:
            raise ProtocolError(f"{what} must be an array of bytes")
    return bytes(items)
