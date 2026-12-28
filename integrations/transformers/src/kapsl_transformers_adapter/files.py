"""The model folder: where it is, what it holds, and what is refused.

A model package must not be able to run code in the adapter, so weights come
from SafeTensors files only, never from a pickle. Code in the folder is
refused by the libraries, which `models` always calls with
`trust_remote_code=False`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

from kapsl_managed_adapter import Failure

WEIGHTS = "model.safetensors"
WEIGHTS_INDEX = "model.safetensors.index.json"
PICKLED_WEIGHTS = "pytorch_model.bin"
# A SafeTensors header is a few hundred KB for the largest models.
MAX_HEADER_BYTES = 100 * 1024 * 1024


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise Failure.invalid_argument(f"read {path}: {error.strerror or error}") from None
    except ValueError as error:
        raise Failure.invalid_argument(f"{path} is not JSON: {error}") from None


@dataclass(frozen=True)
class ModelFiles:
    """A model folder that passed the checks."""

    # What the libraries load: the folder with modules.json, or else
    # `transformer`.
    root: Path
    # The folder with config.json.
    transformer: Path
    config: Dict[str, Any]
    weights: Tuple[Path, ...]

    @classmethod
    def find(cls, model_path: str) -> "ModelFiles":
        """The model `model_path`, its weights file, belongs to."""
        path = Path(model_path)
        if path.suffix != ".safetensors" or not path.is_file():
            raise Failure.invalid_argument(f"{path} is not a SafeTensors file")
        folder = path.parent
        config = read_json(folder / "config.json")
        if not isinstance(config, dict) or not isinstance(config.get("model_type"), str):
            raise Failure.invalid_argument(f"{folder / 'config.json'} is not a Transformers model config")
        weights = _transformer_weights(folder)
        if path not in weights:
            raise Failure.invalid_argument(
                f"{path.name} is not what Transformers loads from this folder, which is {WEIGHTS} or the files in "
                f"{WEIGHTS_INDEX}"
            )
        # Older Sentence Transformers models keep the transformer in a folder
        # of its own, next to the other modules.
        root = folder
        if not (folder / "modules.json").is_file() and (folder.parent / "modules.json").is_file():
            if folder in _module_folders(folder.parent):
                root = folder.parent
        for module in _module_folders(root):
            if module == folder:
                continue
            if (module / WEIGHTS).is_file():
                weights.append(module / WEIGHTS)
            elif (module / PICKLED_WEIGHTS).is_file():
                raise Failure.invalid_argument(
                    f"{module / PICKLED_WEIGHTS} is a pickle file, which this backend does not read; save the model "
                    "again with a current sentence-transformers to get SafeTensors"
                )
        return cls(root, folder, config, tuple(weights))

    def tensors(self) -> Iterator[Tuple[str, int]]:
        """The type and the number of elements of every saved tensor."""
        for path in self.weights:
            yield from _header(path)


def _transformer_weights(folder: Path) -> List[Path]:
    if (folder / WEIGHTS).is_file():
        return [folder / WEIGHTS]
    if not (folder / WEIGHTS_INDEX).is_file():
        return []
    index = read_json(folder / WEIGHTS_INDEX)
    names = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(names, dict) or not all(isinstance(name, str) for name in names.values()):
        raise Failure.invalid_argument(f"{folder / WEIGHTS_INDEX} has no weight_map")
    shards = [folder / name for name in sorted(set(names.values()))]
    for shard in shards:
        if shard.parent != folder or not shard.is_file():
            raise Failure.invalid_argument(f"{folder / WEIGHTS_INDEX} names {shard.name}, which is not in the folder")
    return shards


def _module_folders(root: Path) -> List[Path]:
    """The folders of a Sentence Transformers model's modules, if it is one."""
    listing = root / "modules.json"
    if not listing.is_file():
        return []
    modules = read_json(listing)
    if not isinstance(modules, list) or not all(
        isinstance(module, dict) and isinstance(module.get("path"), str) for module in modules
    ):
        raise Failure.invalid_argument(f"{listing} is not a list of modules")
    folders = [root / module["path"] for module in modules]
    inside = root.resolve()
    if any(folder.resolve() != inside and inside not in folder.resolve().parents for folder in folders):
        raise Failure.invalid_argument(f"{listing} names a folder outside the model")
    return folders


def _header(path: Path) -> Iterator[Tuple[str, int]]:
    """Reads the header only: 8 bytes of length, then JSON."""
    try:
        with path.open("rb") as file:
            length = int.from_bytes(file.read(8), "little")
            if not 0 < length <= MAX_HEADER_BYTES:
                raise ValueError("its header length is not plausible")
            header = json.loads(file.read(length))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            count = 1
            for dimension in tensor["shape"]:
                count *= int(dimension)
            yield str(tensor["dtype"]), count
    except OSError as error:
        raise Failure.invalid_argument(f"read {path}: {error.strerror or error}") from None
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Failure.invalid_argument(f"{path} is not a SafeTensors file: {error}") from None
