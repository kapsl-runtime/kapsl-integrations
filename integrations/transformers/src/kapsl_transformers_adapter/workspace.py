"""How much memory a batch needs besides the weights, from the model's own code.

Running a model on PyTorch's `meta` device goes through all of its steps
with tensors that have a shape and no memory. Counting what those steps
would hold gives the peak for any architecture, before anything is loaded.
"""

from __future__ import annotations

import weakref
from typing import Any, Callable, Dict

import torch
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves


def peak_bytes(model: torch.nn.Module, rows: int, length: int) -> int:
    """The most `model`, which is on `meta`, holds for `rows` texts of
    `length` tokens."""
    ids = torch.zeros((rows, length), dtype=torch.long, device="meta")
    counter = _Counter()
    with torch.no_grad(), counter, _AsOnDevice():
        model(input_ids=ids, attention_mask=torch.ones_like(ids))
    return counter.peak


class _Counter(TorchDispatchMode):
    """Adds up the storage of every tensor that is alive."""

    def __init__(self) -> None:
        super().__init__()
        self._alive: Dict[int, int] = {}
        self._now = 0
        self.peak = 0

    def __torch_dispatch__(self, call: Callable, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        result = call(*args, **(kwargs or {}))
        for leaf in tree_leaves(result):
            if isinstance(leaf, torch.Tensor):
                self._add(leaf.untyped_storage())
        return result

    def _add(self, storage: torch.UntypedStorage) -> None:
        # A view shares the storage of the tensor it shows.
        key, size = storage._cdata, storage.nbytes()
        if size and key not in self._alive:
            self._alive[key] = size
            self._now += size
            self.peak = max(self.peak, self._now)
            weakref.finalize(storage, self._remove, key)

    def _remove(self, key: int) -> None:
        self._now -= self._alive.pop(key)


class _AsOnDevice(TorchFunctionMode):
    """Where `meta` would take other steps than a real device."""

    def __torch_function__(self, call: Callable, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        kwargs = kwargs or {}
        if call is torch.nn.functional.linear:
            return _linear(*args, **kwargs)
        if call is torch.nn.functional.scaled_dot_product_attention:
            return _attention(*args, **kwargs)
        if call is torch.Tensor.__bool__ and args[0].is_meta:
            # Models ask whether the mask hides nothing, to go without one.
            return False
        return call(*args, **kwargs)


def _linear(value: torch.Tensor, weight: torch.Tensor, bias: Any = None) -> torch.Tensor:
    # A real device adds the bias in place.
    return value.new_empty((*value.shape[:-1], weight.shape[0]))


def _attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attn_mask: Any = None, *_: Any, **__: Any
) -> torch.Tensor:
    # The fused kernels hold no scores. They may copy the mask twice: into
    # the type of the query, and to an aligned size.
    copies = [] if attn_mask is None else [query.new_empty(attn_mask.shape) for _copy in range(2)]
    result = query.new_empty((*query.shape[:-1], value.shape[-1]))
    del copies
    return result
