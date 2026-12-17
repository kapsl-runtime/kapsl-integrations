"""Run the conformance kit on the native CPU adapter with a deterministic GGUF."""
import argparse
import hashlib
import json
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

CRATE = Path(__file__).resolve().parents[1]


def tiny_gguf(path):
    """A single-layer llama with zero attention/FFN and logits that always select x."""
    def string(value):
        data = value.encode()
        return struct.pack("<Q", len(data)) + data

    metadata = []
    def field(key, kind, data):
        metadata.append(string(key) + struct.pack("<I", kind) + data)

    field("general.architecture", 8, string("llama"))
    for key, value in {
        "llama.context_length": 512, "llama.embedding_length": 32,
        "llama.block_count": 1, "llama.feed_forward_length": 32,
        "llama.attention.head_count": 1, "llama.attention.head_count_kv": 1,
        "llama.rope.dimension_count": 32, "tokenizer.ggml.bos_token_id": 1,
        "tokenizer.ggml.eos_token_id": 2, "tokenizer.ggml.unknown_token_id": 0,
    }.items():
        field(key, 4, struct.pack("<I", value))
    field("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5))
    field("tokenizer.ggml.model", 8, string("llama"))
    vocab = ["<unk>", "<s>", "</s>", "x", "\u2581"]
    field("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, len(vocab)) + b"".join(map(string, vocab)))
    field("tokenizer.ggml.scores", 9, struct.pack("<IQ5f", 6, 5, 0, 0, 0, 1, 1))
    field("tokenizer.ggml.token_type", 9, struct.pack("<IQ5i", 5, 5, 2, 3, 3, 1, 1))

    tensors = []
    data = bytearray()
    def tensor(name, shape, values):
        data.extend(bytes(-len(data) % 32))
        tensors.append(string(name) + struct.pack("<I", len(shape)) +
                       struct.pack("<" + "Q" * len(shape), *shape) + struct.pack("<IQ", 0, len(data)))
        data.extend(struct.pack("<" + "f" * len(values), *values))

    tensor("token_embd.weight", (32, 5), [1.] * 160)
    tensor("output_norm.weight", (32,), [1.] * 32)
    tensor("output.weight", (32, 5), [0.] * 96 + [1.] * 32 + [0.] * 32)
    for layer in ["attn_norm", "ffn_norm"]:
        tensor(f"blk.0.{layer}.weight", (32,), [1.] * 32)
    for layer in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]:
        tensor(f"blk.0.{layer}.weight", (32, 32), [0.] * 1024)
    prefix = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata)) + b"".join(metadata + tensors)
    path.write_bytes(prefix + bytes(-len(prefix) % 32) + data)


def run(target, base):
    system, library = {
        "win32": ("windows", "kapsl_backend_llama_cpp.dll"),
        "darwin": ("macos", "libkapsl_backend_llama_cpp.dylib"),
        "linux": ("linux", "libkapsl_backend_llama_cpp.so"),
    }[sys.platform]
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)
    root = base / "pack"
    root.mkdir()
    shutil.copyfile(target / library, root / library)
    shutil.copyfile(CRATE.parents[1] / "LICENSE", root / "LICENSE")
    version = re.search(r'^version = "([^"]+)"', (CRATE / "Cargo.toml").read_text(), re.M)[1]
    fields = {
        "schema_version": 1, "backend": "llama-cpp", "profile": "cpu", "pack_version": version,
        "runtime_abi": 1, "adapter_abi": "kapsl-backend-v1", "execution_mode": "native",
        "entrypoint": library, "platform": f"{system}-{arch}", "architecture": arch,
        "model_types": ["causal-lm", "embedding", "seq-classifier"], "formats": ["gguf"],
        "tasks": ["classify", "embed", "generate", "rerank"], "accelerator_profile": "cpu",
        "accelerator_requirements": {"kind": "cpu", "execution_providers": ["cpu"], "implicit_cpu_fallback": False},
        "capabilities": {"batching": True, "streaming": True, "cancellation": True, "memory_reporting": True,
                         "concurrent_inference": True, "kv_participation": False, "governed_device_allocator": False,
                         "scoped_device_allocator": False},
        "memory_behavior": {"planned_reporting": True, "live_reporting": True, "request_reporting": True,
                            "device_allocation": "none", "synchronize_before_free": False},
        "priority": 100, "aliases": ["llama_cpp"], "compatible_kapsl": "=0.3.3",
        "memory": {"host_bytes": 67108864}, "kv_mode": "native", "installer": {"kind": "extract"},
        "settings_schema": {"type": "object", "additionalProperties": False},
        "licenses": [{"name": "Apache-2.0", "path": "LICENSE"}],
    }
    (root / "backend-pack.json").write_text(json.dumps(fields))
    manifest = dict(fields, installed_bytes=sum(p.stat().st_size for p in root.iterdir()),
                    files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()})
    (base / "manifest.json").write_text(json.dumps(manifest))
    tiny_gguf(base / "tiny.gguf")
    def request(count):
        return {"input": {"dtype": "utf8", "shape": [1], "data_base64": "eA=="},
                "metadata": {"temperature": 0., "top_k": 1, "max_new_tokens": count}}
    case = {"model": "tiny.gguf", "invalid_model": "manifest.json", "request": request(3),
            "stream_request": request(128),
            "expect_output": {"dtype": "uint8", "shape": [1, 3], "data_base64": "eHh4"},
            "model_manifest": {"task": "generate", "model_type": "causal-lm", "format": "gguf"}}
    (base / "case.json").write_text(json.dumps(case))
    kit = target / ("kapsl-conformance.exe" if sys.platform == "win32" else "kapsl-conformance")
    subprocess.run([kit, "--root", root, "--manifest", base / "manifest.json", "--case", base / "case.json"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-dir", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run(args.target_dir.resolve(), Path(temp))
