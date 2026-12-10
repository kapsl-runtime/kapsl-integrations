#!/usr/bin/env python3
"""A stand-in for a managed pack's Python (vLLM or SGLang), for the
conformance run.

The adapters run their Python these ways, and this script answers each:

  python -c <probe>                       prints the certified environment
                                          of the pack whose module the probe
                                          imports
  python -m kapsl_vllm_connector.plan ... not supported: the vLLM case uses
                                          kv_cache.mode legacy_fraction
  python -m vllm.entrypoints.openai.api_server --port N ...
  python -m kapsl_sglang_adapter.launch --port N ...
                                          serve /health, /v1/completions
                                          and /v1/chat/completions on
                                          127.0.0.1:N; the SGLang launcher
                                          first checks its KV participant
                                          configuration, as the real one does

Completions echo the prompt. A streamed completion sends one event per
token, `max_tokens` of them, STUB_CHUNK_DELAY seconds apart, so a stream
can be cancelled after its first chunk.
"""

import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUB_CHUNK_DELAY = 0.02

# What certified environments report. Must match the constants in each
# adapter's src/environment.rs, or initialize fails.
VLLM_PROBE_REPORT = {
    "python": "3.12.3",
    "torch": "2.13.0+cu130",
    "torchvision": "0.28.0+cu130",
    "torchaudio": "2.11.0+cu130",
    "vllm": "0.26.1rc1.dev1130+g2ec6f0d71",
    "connector_distribution": "0.7.3",
    "connector": "0.7.3",
    "profile": "vllm-v1-packed-cuda-ipc/flash-attn",
    "elastic_profile": "vllm-v1-packed-cuda-vmm/flash-attn-blnhc",
    "kv_abi_major": 1,
    "kv_abi_minor": 5,
    "cuda_runtime": "13.0",
    "cuda_available": True,
    "planner_schema_version": 1,
    "planner_schema_const": 1,
    "exact_cache_memory_flag": True,
    "exact_cache_memory_guard_compatible": True,
    "no_async_scheduling_flag": True,
    "live_resize_async_scheduling": False,
    "live_resize_drains_tail": False,
}

SGLANG_PROBE_REPORT = {
    "sglang": "0.5.23",
    "adapter_distribution": "0.3.0",
    "adapter": "0.3.0",
    "pinned_sglang": ["0.5.23"],
    "kv_abi_major": 1,
    "kv_abi_minor": 5,
    "participant_config_env": "KAPSL_KV_PARTICIPANT_CONFIG",
    "shared_pool_profile_id": "sglang-v1-striped-cuda-vmm/mha-nhd-token",
    "shared_pool_abi_major": 1,
    "shared_pool_abi_minor": 6,
}
SERVER_MODULES = ("vllm.entrypoints.openai.api_server", "kapsl_sglang_adapter.launch")
EXIT_CONFIG = 78


class Handler(BaseHTTPRequestHandler):
    served_model_name = "model"

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler's name
        sys.stderr.write("stub server: " + (format % args) + "\n")

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b"", "text/plain")
        else:
            self.reply(404, b'{"error": "not found"}', "application/json")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            self.reply(400, b'{"error": "bad json"}', "application/json")
            return
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self.reply(404, b'{"error": "not found"}', "application/json")
            return
        if body.get("model") != self.served_model_name:
            self.reply(404, b'{"error": "unknown model"}', "application/json")
            return
        chat = self.path.endswith("chat/completions")
        if chat:
            prompt = " ".join(str(message.get("content", "")) for message in body.get("messages", []))
        else:
            prompt = str(body.get("prompt", ""))
        tokens = max(1, int(body.get("max_tokens", 16)))
        if body.get("stream"):
            self.stream(prompt, tokens, chat)
        else:
            choice = {"index": 0, "finish_reason": "stop"}
            if chat:
                choice["message"] = {"role": "assistant", "content": prompt}
            else:
                choice["text"] = prompt
            reply = {"id": "cmpl-stub", "object": "text_completion", "choices": [choice],
                     "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            self.reply(200, json.dumps(reply).encode("utf-8"), "application/json")

    def stream(self, prompt, tokens, chat):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            for index in range(tokens):
                text = prompt if index == 0 else "."
                choice = {"index": 0, "delta": {"content": text}} if chat else {"index": 0, "text": text}
                event = {"id": "cmpl-stub", "choices": [choice]}
                self.wfile.write(b"data: " + json.dumps(event).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                time.sleep(STUB_CHUNK_DELAY)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client cancelled

    def reply(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def option(arguments, name):
    index = arguments.index(name)
    return arguments[index + 1]


def probe_report(code):
    if "kapsl_sglang_adapter" in code:
        return SGLANG_PROBE_REPORT
    if "kapsl_vllm_connector" in code:
        return VLLM_PROBE_REPORT
    return None


def participant_problem(environ):
    """Why the SGLang launcher would refuse its KV participant configuration."""
    raw = environ.get(SGLANG_PROBE_REPORT["participant_config_env"])
    if not raw:
        return "no KV participant configuration"
    try:
        config = json.loads(raw)
    except ValueError:
        return "the KV participant configuration is not JSON"
    if config.get("kapsl_kv_mode") != "opaque" or not config.get("kapsl_participant_id"):
        return f"unexpected KV participant configuration {config!r}"
    return None


def main(arguments):
    if arguments[:1] == ["-c"]:
        report = probe_report(arguments[1] if len(arguments) > 1 else "")
        if report is None:
            print("stub python: the probe imports no known pack module", file=sys.stderr)
            return 1
        print(json.dumps(report, sort_keys=True))
        return 0
    if arguments[:1] == ["-m"] and arguments[1:2] and arguments[1] in SERVER_MODULES:
        if arguments[1] == "kapsl_sglang_adapter.launch":
            problem = participant_problem(os.environ)
            if problem:
                print(f"kapsl-sglang-serve: refusing to start SGLang ungoverned: {problem}", file=sys.stderr)
                return EXIT_CONFIG
        Handler.served_model_name = option(arguments, "--served-model-name")
        server = ThreadingHTTPServer(("127.0.0.1", int(option(arguments, "--port"))), Handler)
        server.daemon_threads = True
        print("stub server serving", flush=True)
        server.serve_forever()
        return 0
    print(f"stub python: unsupported arguments {arguments[:2]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
