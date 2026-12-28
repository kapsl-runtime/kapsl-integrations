"""The pack's settings (`metadata.serving.transformers`), checked strictly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

from kapsl_managed_adapter import Failure

DTYPES = ("auto", "float32", "float16", "bfloat16")

# Tokens, padding included, that run through the model at once.
DEFAULT_BATCH_TOKENS = {"cpu": 4096, "cuda": 16384}


@dataclass(frozen=True)
class Settings:
    """`None` means the pack decides."""

    max_batch_tokens: Optional[int] = None
    max_length: Optional[int] = None
    dtype: str = "auto"
    normalize: Optional[bool] = None

    @classmethod
    def parse(cls, options: Mapping[str, Any]) -> "Settings":
        """Must accept and refuse exactly what settings-schema.json does."""
        for name, value in options.items():
            if name in ("max_batch_tokens", "max_length"):
                valid, expected = isinstance(value, int) and not isinstance(value, bool) and value >= 1, "at least 1"
            elif name == "dtype":
                valid, expected = value in DTYPES, f"one of {', '.join(DTYPES)}"
            elif name == "normalize":
                valid, expected = isinstance(value, bool), "true or false"
            else:
                raise Failure.invalid_argument(f"pack settings: unknown setting `{name}`")
            if not valid:
                raise Failure.invalid_argument(f"pack settings: {name} must be {expected}, not {value!r}")
        return cls(**options)

    def batch_tokens(self, device: str, max_length: int) -> int:
        """The token budget of a batch, which always holds the longest text."""
        if self.max_batch_tokens is None:
            return max(DEFAULT_BATCH_TOKENS[device], max_length)
        if self.max_batch_tokens < max_length:
            raise Failure.invalid_argument(
                f"pack settings: max_batch_tokens ({self.max_batch_tokens}) is below the {max_length} tokens one "
                "text may have; raise it or lower max_length"
            )
        return self.max_batch_tokens
