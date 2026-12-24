"""Tiny models with random weights, written the way their libraries save them.

`w0` to `w59` are the words; anything else is the unknown token.
"""

import json
import os
import pathlib

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.modules import Dense
from sentence_transformers.sentence_transformer.modules import Pooling
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3Model,
    RobertaConfig,
    RobertaModel,
)

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
WORDS = SPECIAL + [f"w{index}" for index in range(60)]
POSITIONS = 32
SIZES = {
    "vocab_size": len(WORDS),
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "max_position_embeddings": POSITIONS,
}
# Batches of these need enough memory for more than one step of it.
GROWS = {"intermediate_size": 2048, "max_position_embeddings": 4096}


def tokenizer(path, limit=POSITIONS, **options):
    inner = Tokenizer(models.WordLevel({word: index for index, word in enumerate(WORDS)}, unk_token="[UNK]"))
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    inner.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    options = {"pad_token": "[PAD]", "model_input_names": ["input_ids", "token_type_ids", "attention_mask"], **options}
    PreTrainedTokenizerFast(
        tokenizer_object=inner,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=limit,
        **options,
    ).save_pretrained(path)


def weights(path):
    return str(pathlib.Path(path) / "model.safetensors")


def bert(path, dtype=torch.float32, sizes=None, **options):
    """A plain Transformers model, without modules.json."""
    torch.manual_seed(0)
    config = BertConfig(**{**SIZES, **(sizes or {})})
    BertModel(config).to(dtype).save_pretrained(path)
    tokenizer(path, limit=config.max_position_embeddings, **options)
    return weights(path)


def roberta(path):
    torch.manual_seed(0)
    sizes = {**SIZES, "max_position_embeddings": POSITIONS + 2}
    config = RobertaConfig(**sizes, pad_token_id=1, type_vocab_size=1)
    RobertaModel(config).save_pretrained(path)
    tokenizer(path, limit=512, pad_token="[UNK]", model_input_names=["input_ids", "attention_mask"])
    return weights(path)


def qwen(path):
    """A decoder: it pads on the left, pools the last token and has a chat
    template, like the Qwen3 embedding models."""
    torch.manual_seed(0)
    plain = f"{path}-plain"
    sizes = {**SIZES, "max_position_embeddings": 64}
    config = Qwen3Config(**sizes, num_key_value_heads=2, head_dim=8)
    Qwen3Model(config).save_pretrained(plain)
    text = "{{ m['content'] if m['content'] is string else m['content'][0]['text'] }}"
    template = "{% for m in messages %}w9 " + text + " {% endfor %}"
    tokenizer(
        plain,
        limit=64,
        padding_side="left",
        model_input_names=["input_ids", "attention_mask"],
        chat_template=template,
    )
    transformer = SentenceTransformer(plain, device="cpu")[0]
    SentenceTransformer(modules=[transformer, Pooling(32, "lasttoken")], device="cpu").save_pretrained(str(path))
    return weights(path)


def embedder(path, pooling="cls", dense=None, sizes=None, **options):
    """A Sentence Transformers model, with modules.json."""
    plain = f"{path}-plain"
    bert(plain, sizes=sizes)
    torch.manual_seed(1)
    modules = [SentenceTransformer(plain, device="cpu")[0], Pooling(32, pooling)]
    if dense:
        modules.append(Dense(32, dense))
    SentenceTransformer(modules=modules, device="cpu", **options).save_pretrained(str(path))
    return weights(path)


def classifier(path, labels=3, **config):
    torch.manual_seed(0)
    config = BertConfig(**{**SIZES, **config}, num_labels=labels)
    BertForSequenceClassification(config).save_pretrained(path)
    tokenizer(path, limit=config.max_position_embeddings)
    return weights(path)


def edit_json(path, **changes):
    path = pathlib.Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    value.update(changes)
    path.write_text(json.dumps(value), encoding="utf-8")


def sentence(words, start=0):
    return " ".join(f"w{(start + index * 7) % 60}" for index in range(words))
