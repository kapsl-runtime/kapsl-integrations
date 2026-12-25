"""The shared wire fixture against kapsl_managed_adapter.

../tests/wire/frames.json holds frames exactly as the Rust ABI crate
kapsl-managed-abi writes them; the Rust test ../tests/wire.rs proves that.
Here every command must parse and write back identically, and every
response built from the package's types must equal the fixture's.
"""

import json
import pathlib
import unittest

from kapsl_managed_adapter import (
    BatchingMode,
    BatchingPolicy,
    Capabilities,
    Descriptor,
    ElasticAllocation,
    ErrorCode,
    Failure,
    Health,
    InstanceIdentity,
    MemoryAllocation,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    MemorySource,
    Method,
    Metrics,
    ModelInfo,
    OpenAiChunk,
    OpenAiHeaderName,
    OpenAiWireHeader,
    OpenAiWireResponse,
    OpenAiWireResponseHead,
    Response,
    ResultItem,
    TensorDtype,
    TensorPacket,
)
from kapsl_managed_adapter.protocol import decode_command, encode_frame

FRAMES = json.loads(
    (pathlib.Path(__file__).resolve().parents[2] / "tests" / "wire" / "frames.json").read_text(encoding="utf-8")
)


def canonical(value):
    """JSON text that tells 1 from 1.0 and from true, which == does not."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def head(*headers):
    return OpenAiWireResponseHead(200, tuple(OpenAiWireHeader(name, value) for name, value in headers))


def built():
    """Each response of the fixture, built from the package's types."""
    hello = TensorPacket.utf8("hello")
    descriptor = Descriptor.for_pack(
        backend="fake-python",
        profile="cpu",
        pack_version="0.1.0",
        formats=["kapsl-fake"],
        model_types=["fake-echo"],
        tasks=["generate"],
        capabilities=Capabilities(batching=True, streaming=True, cancellation=True, concurrent_inference=True),
    )
    descriptor_kv = Descriptor.for_pack(
        backend="wire",
        profile="cu130",
        pack_version="1.2.3",
        formats=["safetensors"],
        tasks=["generate", "embed"],
        capabilities=Capabilities(openai_wire=True, kv_participation=True),
    )
    descriptor_elastic = Descriptor.for_pack(
        backend="fake-python",
        profile="cpu",
        pack_version="0.1.0",
        formats=["kapsl-fake"],
        model_types=["fake-echo"],
        tasks=["generate"],
        capabilities=Capabilities(concurrent_inference=True, elastic_memory=True),
    )
    workspace = ElasticAllocation(
        "fake-python:7:2:workspace",
        MemoryDomain.cuda(1),
        (4096, 8192, 18446744073709551615),
        held=4096,
        required=8192,
        wanted=18446744073709551615,
    )
    responses = {
        "descriptor": Response.descriptor(descriptor),
        "descriptor_kv": Response.descriptor(descriptor_kv),
        "descriptor_elastic": Response.descriptor(descriptor_elastic),
        "ack": Response.ack(),
        "memory": Response.memory(
            MemoryReport.of(
                [
                    MemoryAllocation(
                        "fake-python:7:2:weights", MemoryDomain.host(), MemoryClass.PERSISTENT_WEIGHTS, 1048576
                    ),
                    MemoryAllocation(
                        "kv", MemoryDomain.cuda(1), MemoryClass.KV_CACHE, 4096, MemorySource.RUNTIME_MANAGED
                    ),
                ]
            )
        ),
        "memory_empty": Response.memory(MemoryReport()),
        "memory_demand": Response.memory_demand([workspace]),
        "memory_demand_empty": Response.memory_demand([]),
        "metrics": Response.metrics(
            Metrics(
                inference_time=0.5,
                memory_usage=1048576,
                gpu_utilization=0,  # an int here must still be written as a float
                throughput=12.25,
                batch_size=2,
                queue_depth=1,
                error_rate=0.125,
                collected_at_ms=1765324800000,
                kv_cache_bytes_used=1,
                kv_cache_bytes_capacity=2,
                kv_cache_blocks_total=3,
                kv_cache_blocks_free=4,
                kv_cache_sequences=5,
                kv_cache_evicted_blocks=6,
                kv_cache_evicted_sequences=7,
                kv_cache_packed_layers=8,
                kv_cache_cpu_offloaded_blocks=9,
                prompt_tokens_total=10,
                generated_tokens_total=11,
                decode_steps_total=12,
                decode_tokens_evaluated_total=13,
                kv_partial_reuse_hits_total=14,
                kv_partial_reuse_tokens_saved_total=15,
                engine_health=1,
                onnx_session_pool_total=16,
                onnx_session_pool_idle=17,
                onnx_session_pool_waits_total=18,
                onnx_session_pool_wait_seconds_total=0.75,
            )
        ),
        "model_info": Response.model_info(
            ModelInfo(
                input_names=("input",),
                output_names=("echo",),
                input_shapes=((-1,),),
                output_shapes=((-1,),),
                framework="kapsl-fake",
                model_version="0.1.0",
                peak_concurrency=8,
            )
        ),
        "model_info_typed": Response.model_info(
            ModelInfo(
                input_names=("ids", "mask"),
                output_names=("logits",),
                input_shapes=((-1, 128), (-1, 128)),
                output_shapes=((-1, 2),),
                input_dtypes=("int64", "int64"),
                output_dtypes=("float32",),
            )
        ),
        "batching_policy": Response.batching_policy(BatchingPolicy(BatchingMode.REQUEST_COALESCING, 8)),
        "batching_policy_delegated": Response.batching_policy(
            BatchingPolicy(
                BatchingMode.DELEGATED, 4, queue_delay_ms=2, max_batched_tokens=4096, supports_priority=True
            )
        ),
        "kv_capabilities": Response.kv_capabilities(
            {
                "abi_version": {"major": 1, "minor": 5},
                "tier": "kv_connected",
                "metadata_mode": "opaque",
                "ownership": "backend",
                "features": ["capacity_leasing"],
                "transports": [{"kind": "backend_opaque"}],
            }
        ),
        "health": Response.health(Health(False, "the server exited")),
        "result": Response.result(ResultItem(12, hello)),
        "result_openai": Response.result(
            ResultItem(
                16,
                OpenAiWireResponse(
                    head((OpenAiHeaderName.CONTENT_TYPE, b"app"), (OpenAiHeaderName.REQUEST_ID, b"x")), b"{}"
                ),
            )
        ),
        "batch_result": Response.batch_result(
            [
                ResultItem(13, hello),
                ResultItem(14, TensorPacket((1,), TensorDtype.INT64, (42).to_bytes(8, "little"))),
            ]
        ),
        "stream_chunk_head": Response.stream_chunk(
            15,
            0,
            head(
                (OpenAiHeaderName.CONTENT_TYPE, b"t"),
                (OpenAiHeaderName.CACHE_CONTROL, b"n"),
                (OpenAiHeaderName.RETRY_AFTER, b"1"),
                (OpenAiHeaderName.PROCESSING_MILLISECONDS, b"5"),
            ),
        ),
        "stream_chunk_bytes": Response.stream_chunk(15, 1, OpenAiChunk(b"data")),
        "stream_chunk_tensor": Response.stream_chunk(12, 18446744073709551614, hello),
        "stream_end": Response.stream_end(15, 2, None),
        "stream_end_failed": Response.stream_end(15, 1, Failure.cancelled()),
        "cancelled": Response.cancelled([13, 15]),
    }
    for code in ErrorCode:
        responses[f"error_{code.value}"] = Response.error(Failure(code, f"a {code.value} failure — café"))
    return responses


class WireFixture(unittest.TestCase):
    def test_every_command_parses_and_writes_back_identically(self):
        methods = set()
        for frame in FRAMES["commands"]:
            with self.subTest(method=frame["body"]["method"], id=frame["id"]):
                envelope = decode_command((json.dumps(frame) + "\n").encode("utf-8"))
                envelope.body.validate()
                methods.add(envelope.body.method)
                self.assertEqual(canonical(envelope.to_json()), canonical(frame))
        self.assertEqual(methods, set(Method))

    def test_every_response_is_written_as_the_abi_writes_it(self):
        responses = built()
        self.assertEqual(sorted(responses), sorted(FRAMES["responses"]))
        for name, body in responses.items():
            with self.subTest(response=name):
                self.assertEqual(canonical(body), canonical(FRAMES["responses"][name]))

    def test_responses_are_framed_with_the_owner_and_exact_integers(self):
        owner = InstanceIdentity(**FRAMES["owner"])
        for name, body in built().items():
            with self.subTest(response=name):
                frame = encode_frame(owner, 18446744073709551615, body)
                self.assertTrue(frame.endswith(b"\n"))
                self.assertEqual(frame.count(b"\n"), 1)
                self.assertEqual(
                    canonical(json.loads(frame)),
                    canonical(
                        {
                            "protocol_version": 1,
                            "owner": FRAMES["owner"],
                            "id": 18446744073709551615,
                            "body": FRAMES["responses"][name],
                        }
                    ),
                )


if __name__ == "__main__":
    unittest.main()
