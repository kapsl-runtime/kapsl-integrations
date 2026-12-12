#!/usr/bin/env python3
"""A stand-in for the vLLM pack's Python, for the conformance run.

The adapter runs its Python three ways, and this script answers each:

  python -c <probe>                       prints the certified environment
  python -m kapsl_vllm_connector.plan ... not supported: the case uses
                                          kv_cache.mode legacy_fraction
  python -m vllm.entrypoints.openai.api_server --port N ...
                                          serves /health, /v1/completions
                                          and /v1/chat/completions on
                                          127.0.0.1:N

Completions echo the prompt. A streamed completion sends one event per
token, `max_tokens` of them, STUB_CHUNK_DELAY seconds apart, so a stream
can be cancelled after its first chunk.
"""

import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STUB_CHUNK_DELAY = 0.02

# What a certified environment reports. Must match the constants in
# integrations/vllm/adapter/src/environment.rs, or initialize fails.
PROBE_REPORT = {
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


class Handler(BaseHTTPRequestHandler):
    served_model_name = "model"

    def log_message(self, format, *args):  # noqa: A002 - BaseHTTPRequestHandler's name
        sys.stderr.write("stub vLLM: " + (format % args) + "\n")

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


def main(arguments):
    if arguments[:1] == ["-c"]:
        print(json.dumps(PROBE_REPORT, sort_keys=True))
        return 0
    if arguments[:2] == ["-m", "vllm.entrypoints.openai.api_server"]:
        Handler.served_model_name = option(arguments, "--served-model-name")
        server = ThreadingHTTPServer(("127.0.0.1", int(option(arguments, "--port"))), Handler)
        server.daemon_threads = True
        print("stub vLLM serving", flush=True)
        server.serve_forever()
        return 0
    print(f"stub python: unsupported arguments {arguments[:2]}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
