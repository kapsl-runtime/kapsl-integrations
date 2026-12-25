"""The models themselves, one class per task, run with PyTorch.

`embed` and `rerank` go through Sentence Transformers, because a model's
folder says how its token vectors become one vector or score (pooling,
extra layers, prompts) and that library defines those files. `classify` is
plain Transformers.

Importing this module imports PyTorch, so `backend` does it on a thread.
"""

from __future__ import annotations

import abc
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from kapsl_managed_adapter import Cancellation, Failure
from sentence_transformers import CrossEncoder, SentenceTransformer
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .batcher import Features, feature_length
from .files import ModelFiles
from .workspace import peak_bytes

log = logging.getLogger(__name__)

# What the engine's /v1/embeddings takes per text. Models made for longer
# texts need a lot of workspace, so more has to be asked for (`max_length`).
DEFAULT_MAX_LENGTH = 8192
# What a tokenizer may give the model for a text.
FEATURES = ("input_ids", "attention_mask", "token_type_ids")
LOCAL_ONLY = {"local_files_only": True, "trust_remote_code": False}
# Sentence Transformers cuts a long text by itself. Here it is refused: a
# vector of half a text looks like any other. And the texts of a request are
# padded later, with the batch they run in.
TOKENIZE_ONLY = {"text": {"truncation": False, "padding": False}, "common": {"return_tensors": None}}
# Texts per call of the tokenizer, between which a request can be cancelled.
TOKENIZE_AT_ONCE = 256

# A text, a query and a document, or the token IDs of a text.
Item = Union[str, Tuple[str, str], np.ndarray]


def build_empty(files: ModelFiles, task: str, dtype: str) -> torch.nn.Module:
    """The model without its weights, to learn from it what loading and
    running it takes."""
    names = files.config.get("architectures") or []
    if task != "embed" and not any(str(name).endswith("ForSequenceClassification") for name in names):
        raise Failure.invalid_argument(
            f"task `{task}` needs a sequence classification model, and config.json says "
            f"{', '.join(map(str, names)) or 'nothing about the architecture'}"
        )
    try:
        config = AutoConfig.from_pretrained(files.transformer, **LOCAL_ONLY)
        config.use_cache = False
        with torch.device("meta"):
            empty = AutoModel.from_config(config, trust_remote_code=False, dtype=getattr(torch, dtype))
    except Exception as error:  # noqa: BLE001 - whatever the model's config causes
        raise _unusable(files, error) from error
    if task == "embed" and config.is_encoder_decoder:
        # Sentence Transformers runs the encoder only.
        empty = empty.get_encoder()
    return empty.eval()


def length_limit(empty: torch.nn.Module, setting: Optional[int]) -> int:
    """The most tokens one text may have, as far as it is known before the
    model is loaded."""
    positions = getattr(empty.config, "max_position_embeddings", None)
    if not isinstance(positions, int) or positions < 1:
        # Relative positions, which have no end.
        positions = None
    for name, module in empty.named_modules():
        # RoBERTa and its relatives number positions from the padding index.
        if name.endswith("position_embeddings") and getattr(module, "padding_idx", None) is not None:
            positions = min(positions or module.num_embeddings, module.num_embeddings - module.padding_idx - 1)
    if setting is None:
        return min(positions or DEFAULT_MAX_LENGTH, DEFAULT_MAX_LENGTH)
    if positions is not None and setting > positions:
        raise Failure.invalid_argument(
            f"pack settings: max_length is {setting} and the model has {positions} positions"
        )
    return setting


def batch_peak(empty: torch.nn.Module, shapes: Sequence[Tuple[int, int]]) -> int:
    """The most memory a batch of one of `shapes` takes."""
    try:
        return max(peak_bytes(empty, texts, length) for texts, length in shapes)
    except Exception as error:  # noqa: BLE001 - whatever step has no size without its values
        raise Failure.unsupported(
            f"the memory a {empty.config.model_type} model needs cannot be planned: {error}"
        ) from error


def _unusable(files: ModelFiles, error: Exception) -> Failure:
    if "auto_map" in files.config and "trust_remote_code" in str(error):
        return Failure.unsupported("the model needs the Python code in its folder, which this backend does not run")
    return Failure.invalid_argument(f"Transformers cannot use this model: {error}")


@dataclass(frozen=True)
class LoadOptions:
    """What `load_model` needs besides the files."""

    task: str
    # `cpu` or `cuda:<index>`.
    device: str
    dtype: str
    # From `length_limit`, and whether the package set it.
    max_length: int
    max_length_is_set: bool
    # `metadata.<task>` of the package.
    metadata: Mapping[str, Any]
    normalize: Optional[bool]


class TextModel(abc.ABC):
    """A loaded model. `tokenize` and `forward` each run on a thread of their
    own: a fast tokenizer is not safe to call from two."""

    # The name and the width of the output, which has a row per text.
    output: str
    width: int

    def __init__(self, options: LoadOptions, library_length: Optional[int]) -> None:
        self.device = torch.device(options.device)
        self.max_length = options.max_length
        # A model is often made for shorter texts than it has positions.
        if library_length and not options.max_length_is_set:
            self.max_length = min(self.max_length, library_length)

    def _start(self, tokenizer: Any, vocabulary: int, sample: Item) -> None:
        """Checks what the tokenizer makes of `sample`."""
        if tokenizer.pad_token_id is None:
            raise Failure.unsupported("the model's tokenizer has no padding token, so texts cannot run together")
        # Advice that does not apply: `forward` pads on its own, and
        # `tokenize` refuses a text that is too long.
        for advice in (
            "Asking-to-pad-a-fast-tokenizer",
            "sequence-length-is-longer-than-the-specified-maximum",
        ):
            getattr(tokenizer, "deprecation_warnings", {})[advice] = True
        self._tokenizer = tokenizer
        self._vocabulary = vocabulary
        prepared = dict(self._prepare([sample]))
        self._sample = {name: value[0] for name, value in prepared.items() if isinstance(value, list)}
        # The rest, like the length of the prompt, is the same for every text.
        self._constants = {name: value for name, value in prepared.items() if name not in self._sample}
        if "input_ids" not in self._sample or not set(self._sample) <= set(FEATURES):
            raise Failure.unsupported(
                f"the model takes {', '.join(self._sample)}; this backend gives {', '.join(FEATURES)}"
            )

    @abc.abstractmethod
    def _prepare(self, texts: Sequence[Item]) -> Mapping[str, Any]:
        """Tokenizes: for each name in FEATURES, a list per text."""

    @abc.abstractmethod
    def _rows(self, features: Dict[str, Any]) -> torch.Tensor:
        """Runs the model: a row per text, as float32."""

    def tokenize(self, items: Sequence[Item], cancel: Cancellation) -> List[Features]:
        texts = [item for item in items if not isinstance(item, np.ndarray)]
        tokenized: List[Features] = []
        for start in range(0, len(texts), TOKENIZE_AT_ONCE):
            cancel.raise_if_cancelled()
            some = texts[start : start + TOKENIZE_AT_ONCE]
            prepared = self._prepare(some)
            tokenized += [{name: prepared[name][index] for name in self._sample} for index in range(len(some))]
        rest = iter(tokenized)
        features = [self._from_ids(item.tolist()) if isinstance(item, np.ndarray) else next(rest) for item in items]
        for item, one in zip(items, features):
            self._check(item, one)
        return features

    def _from_ids(self, ids: List[int]) -> Features:
        """As the tokenizer would: attend to everything, one segment."""
        values = {"attention_mask": 1, "token_type_ids": 0}
        return {name: ids if name == "input_ids" else [values[name]] * len(ids) for name in self._sample}

    def _check(self, item: Item, features: Features) -> None:
        length = feature_length(features)
        if length == 0:
            raise Failure.invalid_argument("a text has no tokens")
        if length > self.max_length:
            what = "a query and document have" if isinstance(item, tuple) else "a text has"
            raise Failure.invalid_argument(
                f"{what} {length} tokens and the model takes {self.max_length}; shorten it, or raise max_length if "
                "the model has more positions"
            )
        # On a GPU, looking up a token that does not exist breaks the process.
        if min(features["input_ids"]) < 0 or max(features["input_ids"]) >= self._vocabulary:
            raise Failure.invalid_argument(f"a token ID is outside the model's vocabulary of {self._vocabulary}")

    def forward(self, batch: Sequence[Features]) -> np.ndarray:
        with torch.inference_mode():
            padded = self._tokenizer.pad([dict(features) for features in batch], padding=True, return_tensors="pt")
            features = {name: tensor.to(self.device) for name, tensor in padded.items()}
            return self._rows({**features, **self._constants}).float().cpu().numpy()

    def warm_up(self, shapes: Sequence[Tuple[int, int]]) -> None:
        """Runs the model, and learns the width of its output.

        On a GPU it runs the largest batches there can be, so a plan that is
        too small fails the load and not a request later.
        """
        self.width = int(self.forward([self._sample]).shape[1])
        if self.device.type != "cpu":
            self.try_batches(shapes)

    def try_batches(self, shapes: Sequence[Tuple[int, int]]) -> None:
        for texts, length in shapes:
            self.forward(self.batch_of(texts, length))

    def batch_of(self, texts: int, length: int) -> List[Features]:
        lengths = [length] * texts
        if texts > 1 and length > 1:
            # One is shorter: a model skips the mask when none is padded.
            lengths[-1] -= 1
        token = next((token for token in self._sample["input_ids"] if token != self._tokenizer.pad_token_id), 0)
        return [self._from_ids([token] * length) for length in lengths]


class Embedder(TextModel):
    output = "embedding"

    def __init__(self, files: ModelFiles, options: LoadOptions) -> None:
        if not (files.root / "modules.json").is_file():
            log.warning("the model has no modules.json, so an embedding is the mean of its token vectors")
        self._model = SentenceTransformer(
            str(files.root),
            device=options.device,
            model_kwargs={"use_safetensors": True, "dtype": getattr(torch, options.dtype)},
            **LOCAL_ONLY,
        ).eval()
        # The library gives the type to the transformer only.
        for module in list(self._model)[1:]:
            module.to(getattr(torch, options.dtype))
        super().__init__(options, self._model.max_seq_length)
        self._prompt = _default_prompt(self._model)
        self._normalize = options.normalize
        if self._normalize is None:
            self._normalize = _flag(options.metadata, "normalize", "metadata.embed.normalize")
        self._start(self._model.tokenizer, _vocabulary(self._model[0].model), "a")

    def _prepare(self, texts: Sequence[Item]) -> Mapping[str, Any]:
        return self._model.preprocess(list(texts), prompt=self._prompt, processing_kwargs=TOKENIZE_ONLY)

    def tokenize(self, items: Sequence[Item], cancel: Cancellation) -> List[Features]:
        if self._prompt and any(isinstance(item, np.ndarray) for item in items):
            raise Failure.invalid_argument("the model puts a prompt before every text, so send text and not token IDs")
        return super().tokenize(items, cancel)

    def _rows(self, features: Dict[str, Any]) -> torch.Tensor:
        rows = self._model(features)["sentence_embedding"].float()
        if self._model.truncate_dim is not None:
            rows = rows[:, : self._model.truncate_dim]
        return torch.nn.functional.normalize(rows, dim=1) if self._normalize else rows


class Reranker(TextModel):
    output = "scores"

    def __init__(self, files: ModelFiles, options: LoadOptions) -> None:
        self._model = CrossEncoder(
            str(files.root),
            device=options.device,
            model_kwargs={"use_safetensors": True, "dtype": getattr(torch, options.dtype)},
            **LOCAL_ONLY,
        ).eval()
        if self._model.num_labels != 1:
            raise Failure.invalid_argument(
                f"a reranker gives one score and this model gives {self._model.num_labels}; serve it as `classify`"
            )
        super().__init__(options, self._model.max_seq_length)
        self._prompt = _default_prompt(self._model)
        self._start(self._model.tokenizer, _vocabulary(self._model[0].model), ("a", "a"))

    def _prepare(self, texts: Sequence[Item]) -> Mapping[str, Any]:
        return self._model.preprocess(list(texts), prompt=self._prompt, processing_kwargs=TOKENIZE_ONLY)

    def _rows(self, features: Dict[str, Any]) -> torch.Tensor:
        # In float32, where close scores still differ.
        return self._model.activation_fn(self._model(features)["scores"].float()).reshape(-1, 1)


class Classifier(TextModel):
    output = "probabilities"

    def __init__(self, files: ModelFiles, options: LoadOptions) -> None:
        self._model = AutoModelForSequenceClassification.from_pretrained(
            files.transformer, use_safetensors=True, dtype=getattr(torch, options.dtype), **LOCAL_ONLY
        )
        self._model = self._model.to(options.device).eval()
        # A decoder would keep the keys and values of every layer.
        self._model.config.use_cache = False
        tokenizer = AutoTokenizer.from_pretrained(files.transformer, **LOCAL_ONLY)
        super().__init__(options, tokenizer.model_max_length)
        config = self._model.config
        if not _flag(options.metadata, "apply_softmax", "metadata.classify.apply_softmax"):
            self._activation = None
        # As the Transformers pipeline chooses it.
        elif config.problem_type == "regression":
            self._activation = None
        elif config.problem_type == "multi_label_classification" or config.num_labels == 1:
            self._activation = torch.sigmoid
        else:
            self._activation = lambda logits: torch.softmax(logits, dim=-1)
        self._start(tokenizer, _vocabulary(self._model), "a")

    def _prepare(self, texts: Sequence[Item]) -> Mapping[str, Any]:
        return self._tokenizer(list(texts), truncation=False)

    def _rows(self, features: Dict[str, Any]) -> torch.Tensor:
        logits = self._model(**features).logits.float()
        return logits if self._activation is None else self._activation(logits)


MODELS = {"embed": Embedder, "rerank": Reranker, "classify": Classifier}


def load_model(files: ModelFiles, options: LoadOptions) -> TextModel:
    try:
        return MODELS[options.task](files, options)
    except (Failure, MemoryError, RuntimeError):
        # `backend` tells a lack of memory from the rest.
        raise
    except Exception as error:  # noqa: BLE001 - whatever the model's files cause
        raise _unusable(files, error) from error


def _default_prompt(model: Any) -> Optional[str]:
    """The text the model's own configuration puts before every input."""
    return model.prompts.get(model.default_prompt_name) or None if model.default_prompt_name else None


def _vocabulary(transformer: Any) -> int:
    return int(transformer.get_input_embeddings().weight.shape[0])


def _flag(metadata: Mapping[str, Any], name: str, where: str) -> bool:
    value = metadata.get(name, True)
    if not isinstance(value, bool):
        raise Failure.invalid_argument(f"{where} must be true or false")
    return value
