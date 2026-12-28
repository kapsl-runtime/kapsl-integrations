"""Reading and checking messages: what the protocol refuses, and what the
engine's JSON types tolerate."""

import json
import unittest

from kapsl_managed_adapter import (
    MAX_FRAME_BYTES,
    Admission,
    Capabilities,
    Command,
    Descriptor,
    ElasticAllocation,
    Failure,
    InferenceRequest,
    InstanceIdentity,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    Method,
    Metrics,
    OpenAiEndpoint,
    OpenAiFormat,
    OpenAiWireRequest,
    ProtocolError,
    Request,
    Response,
    TensorDtype,
    TensorPacket,
)
from kapsl_managed_adapter.protocol import FrameTooLarge, decode_command, encode_frame

OWNER = {"instance_id": "p-1", "model_id": 1, "replica_id": 0}
HELLO = {"shape": [5], "dtype": "string", "data_base64": "aGVsbG8="}


def frame(body, **changes):
    return (json.dumps({"protocol_version": 1, "owner": OWNER, "id": 1, "body": body, **changes}) + "\n").encode()


def tensors(request_id=1, **request):
    return {"request_id": request_id, "input": {"kind": "tensors", "request": {"input": HELLO, **request}}}


def grant(*request_ids):
    return {"grant_id": "g", "request_ids": list(request_ids), "limits": {"allocations": []}}


class Frames(unittest.TestCase):
    def test_a_frame_needs_its_line_feed_and_its_bound(self):
        with self.assertRaisesRegex(ProtocolError, "oversized or incomplete"):
            decode_command(frame({"method": "describe"})[:-1])
        with self.assertRaisesRegex(ProtocolError, "oversized or incomplete"):
            decode_command(b" " * MAX_FRAME_BYTES + b"\n")

    def test_json_that_is_not_json_is_refused(self):
        for line in (b"\n", b"[]\n", b'{"id": NaN}\n', b"\xff\n", b'{"a":1}{"b":2}\n'):
            with self.subTest(line=line), self.assertRaises(ProtocolError):
                decode_command(line)

    def test_the_protocol_s_own_messages_refuse_unknown_fields(self):
        cases = {
            "the envelope": frame({"method": "describe"}, extra=1),
            "the owner": frame({"method": "describe"}, owner={**OWNER, "extra": 1}),
            "a command": frame({"method": "cancel", "request_ids": [1], "extra": 1}),
            "a request": frame({"method": "planned_request_memory", "request": {**tensors(), "extra": 1}}),
            "an input": frame(
                {
                    "method": "planned_request_memory",
                    "request": {"request_id": 1, "input": {"kind": "tensors", "request": {"input": HELLO}, "extra": 1}},
                }
            ),
            "an admission": frame({"method": "load", "model_path": "m", "admission": {**grant(), "extra": 1}}),
        }
        for what, line in cases.items():
            with self.subTest(what=what), self.assertRaisesRegex(ProtocolError, "unknown field `extra`"):
                decode_command(line)

    def test_the_engine_s_json_types_ignore_unknown_fields(self):
        body = {
            "method": "planned_request_memory",
            "request": tensors(metadata={"max_tokens": 4, "later": True}, later=1),
        }
        request = decode_command(frame(body)).body.request
        self.assertEqual(request.tensors().metadata.max_new_tokens, 4)

    def test_a_missing_field_is_refused(self):
        with self.assertRaisesRegex(ProtocolError, "`load` is missing `admission`"):
            decode_command(frame({"method": "load", "model_path": "m"}))
        with self.assertRaisesRegex(ProtocolError, "frame is missing `owner`"):
            decode_command(b'{"protocol_version": 1, "id": 1, "body": {"method": "describe"}}\n')

    def test_integers_are_exact(self):
        top = (1 << 64) - 1
        envelope = decode_command(frame({"method": "cancel", "request_ids": [top]}, id=top))
        self.assertEqual((envelope.id, envelope.body.request_ids), (top, (top,)))
        self.assertIn(str(top).encode(), encode_frame(InstanceIdentity("p-1", 1, 0), top, Response.cancelled([top])))
        for wrong in (1.0, True, "1", -1, 1 << 64, None):
            with self.subTest(id=wrong), self.assertRaises(ProtocolError):
                decode_command(frame({"method": "describe"}, id=wrong))
        with self.assertRaises(ProtocolError):
            decode_command(frame({"method": "describe"}, owner={**OWNER, "model_id": 1 << 32}))

    def test_the_owner_s_instance_id_is_an_identifier(self):
        for wrong in ("", "a b", "é", "x" * 129):
            with self.subTest(instance_id=wrong), self.assertRaisesRegex(ProtocolError, "instance_id"):
                decode_command(frame({"method": "describe"}, owner={**OWNER, "instance_id": wrong}))

    def test_a_response_that_does_not_fit_or_is_not_json_is_refused(self):
        owner = InstanceIdentity("p-1", 1, 0)
        with self.assertRaises(FrameTooLarge):
            encode_frame(owner, 1, {"kind": "health", "healthy": True, "details": "x" * MAX_FRAME_BYTES})
        with self.assertRaises(ValueError):
            encode_frame(owner, 1, {"kind": "metrics", "metrics": {"throughput": float("nan")}})
        long = Failure.backend_error("x" * (MAX_FRAME_BYTES * 2))
        self.assertLess(len(encode_frame(owner, 1, Response.error(long))), 64 * 1024)


class Commands(unittest.TestCase):
    def invalid(self, body, message):
        command = decode_command(frame(body)).body
        with self.assertRaisesRegex(ValueError, message):
            command.validate()

    def test_what_validate_refuses(self):
        self.invalid({"method": "cancel", "request_ids": []}, "distinct nonzero request IDs")
        self.invalid({"method": "cancel", "request_ids": [1, 1]}, "distinct nonzero request IDs")
        self.invalid({"method": "cancel", "request_ids": [0]}, "distinct nonzero request IDs")
        self.invalid({"method": "planned_memory", "model_path": ""}, "model path must not be empty")
        self.invalid({"method": "load", "model_path": "", "admission": grant()}, "model path must not be empty")
        self.invalid({"method": "load", "model_path": "m", "admission": grant(1)}, "foreign ownership")
        self.invalid({"method": "resize_memory", "admission": grant(1)}, "foreign ownership")
        self.invalid({"method": "infer", "request": tensors(1), "admission": grant(2)}, "foreign ownership")
        self.invalid({"method": "infer", "request": tensors(1), "admission": grant()}, "foreign ownership")
        self.invalid({"method": "infer", "request": tensors(0), "admission": grant(0)}, "nonzero engine request ID")
        self.invalid({"method": "infer_batch", "requests": [], "admission": grant()}, "must not be empty")
        self.invalid(
            {"method": "infer_batch", "requests": [tensors(1), tensors(1)], "admission": grant(1, 1)},
            "foreign ownership",
        )
        self.invalid(
            {"method": "infer", "request": tensors(1), "admission": {**grant(1), "grant_id": " "}},
            "foreign ownership",
        )
        self.invalid(
            {"method": "infer", "request": tensors(1, metadata={"auth_token": "secret"}), "admission": grant(1)},
            "public credentials",
        )
        self.invalid(
            {
                "method": "infer",
                "request": tensors(
                    1, additional_inputs=[{"name": "a", "tensor": HELLO}, {"name": "a", "tensor": HELLO}]
                ),
                "admission": grant(1),
            },
            "distinct nonempty names",
        )

    def test_initialize_needs_identity_a_manifest_object_and_distinct_devices(self):
        config = {
            "backend": "b",
            "profile": "p",
            "pack_version": "1",
            "devices": [{"kind": "cpu", "device_id": 0}],
            "manifest": {},
            "options": {},
        }
        decode_command(frame({"method": "initialize", "config": config})).body.validate()
        for change, message in (
            ({"backend": " "}, "signed identity"),
            ({"manifest": []}, "signed identity"),
            ({"devices": []}, "signed identity"),
            ({"devices": [{"kind": "cpu", "device_id": 0}, {"kind": "cpu", "device_id": 0}]}, "duplicate device"),
            ({"devices": [{"kind": " ", "device_id": 0}]}, "duplicate device"),
        ):
            with self.subTest(change=change):
                self.invalid({"method": "initialize", "config": {**config, **change}}, message)
        with self.assertRaisesRegex(ProtocolError, "options must be an object"):
            decode_command(frame({"method": "initialize", "config": {**config, "options": []}}))

        # Elastic memory is off unless the engine says so.
        self.assertFalse(decode_command(frame({"method": "initialize", "config": config})).body.config.elastic_memory)
        on = decode_command(frame({"method": "initialize", "config": {**config, "elastic_memory": True}}))
        self.assertTrue(on.body.config.elastic_memory)
        with self.assertRaisesRegex(ProtocolError, "elastic_memory must be"):
            decode_command(frame({"method": "initialize", "config": {**config, "elastic_memory": 1}}))

    def test_a_request_gives_its_input_by_kind(self):
        tensor_request = Request(1, InferenceRequest(TensorPacket.utf8("hi")))
        self.assertEqual(tensor_request.tensors().input.text(), "hi")
        with self.assertRaises(Failure) as raised:
            tensor_request.openai_wire()
        self.assertEqual(raised.exception.code.value, "unsupported")
        wire = Request(2, OpenAiWireRequest(OpenAiEndpoint.CHAT_COMPLETIONS, OpenAiFormat.JSON, b"{}"))
        self.assertEqual(wire.openai_wire().endpoint.path, "/v1/chat/completions")
        with self.assertRaises(Failure):
            wire.tensors()
        wire.validate()
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            Request(3, OpenAiWireRequest(OpenAiEndpoint.COMPLETIONS, OpenAiFormat.JSON, b"")).validate()
        command = Command(Method.INFER, request=wire, admission=Admission("g", (2,), MemoryReport()))
        self.assertEqual(command.to_json()["request"]["input"]["kind"], "openai_wire")


class Tensors(unittest.TestCase):
    def test_bytes_arrive_as_base64_or_as_numbers_never_both(self):
        self.assertEqual(TensorPacket.from_json(HELLO).data, b"hello")
        self.assertEqual(TensorPacket.from_json({"shape": [5], "dtype": "utf8", "base64": "aGVsbG8="}).data, b"hello")
        self.assertEqual(
            TensorPacket.from_json({"shape": [2], "dtype": "u8", "data": [1, 255], "data_base64": None}).data,
            b"\x01\xff",
        )
        for wrong in (
            {"shape": [5], "dtype": "string"},
            {"shape": [5], "dtype": "string", "data": [1], "data_base64": "aGVsbG8="},
            {"shape": [5], "dtype": "string", "data_base64": "not base64!"},
            {"shape": [5], "dtype": "string", "data_base64": "aGVsbG8"},
            {"shape": [5], "dtype": "complex64", "data_base64": "aGVsbG8="},
            {"shape": [1], "dtype": "uint8", "data": [256]},
            {"shape": [1.0], "dtype": "uint8", "data": [1]},
        ):
            with self.subTest(tensor=wrong), self.assertRaises(ProtocolError):
                TensorPacket.from_json(wrong)

    def test_the_bytes_must_fill_the_shape(self):
        TensorPacket((2, 3), TensorDtype.FLOAT32, bytes(24)).validate()
        TensorPacket((), TensorDtype.INT64, bytes(8)).validate()
        for wrong in (
            TensorPacket((2, 3), TensorDtype.FLOAT32, bytes(23)),
            TensorPacket((0,), TensorDtype.UINT8, b""),
            TensorPacket((-1,), TensorDtype.UINT8, b"x"),
            TensorPacket.utf8(""),
        ):
            with self.subTest(tensor=wrong), self.assertRaises(ValueError):
                wrong.validate()
        self.assertEqual(TensorPacket.utf8("café").shape, (5,))
        self.assertEqual(TensorPacket.utf8("café").text(), "café")


class Reports(unittest.TestCase):
    def test_a_memory_report_needs_distinct_named_typed_rows(self):
        report = MemoryReport.single("a", MemoryDomain.cuda(0), MemoryClass.KV_CACHE, 10)
        report.validate()
        self.assertEqual(report.total_bytes(), 10)
        self.assertEqual(report.bytes_for_domain(MemoryDomain.cuda(0)), 10)
        self.assertEqual(report.bytes_for_domain(MemoryDomain.host()), 0)
        same_id_other_domain = MemoryReport(
            report.allocations + MemoryReport.single("a", MemoryDomain.host(), MemoryClass.KV_CACHE, 1).allocations
        )
        same_id_other_domain.validate()
        for wrong in (
            MemoryReport(report.allocations * 2),
            MemoryReport.single(" ", MemoryDomain.host(), MemoryClass.KV_CACHE, 1),
            MemoryReport.single("a", MemoryDomain.host(), "kv-cache", 1),
            MemoryReport.single("a", MemoryDomain.host(), MemoryClass.KV_CACHE, -1),
            MemoryReport.single("a", MemoryDomain.host(), MemoryClass.KV_CACHE, 1.5),
            MemoryReport.single("a", MemoryDomain("cuda"), MemoryClass.KV_CACHE, 1),
            MemoryReport.single("a", MemoryDomain("moon"), MemoryClass.KV_CACHE, 1),
            MemoryReport(({"allocation_id": "a"},)),
        ):
            with self.subTest(report=wrong), self.assertRaises(ValueError):
                wrong.validate()

    def test_an_elastic_allocation_speaks_in_its_steps(self):
        fields = dict(allocation_id="a", domain=MemoryDomain.cuda(0), steps=(64, 128, 512), held=64, required=64,
                      wanted=512)
        ElasticAllocation(**fields).validate()
        for changes, message in (
            ({"allocation_id": " "}, "needs an id"),
            ({"domain": MemoryDomain("moon")}, "not a complete memory domain"),
            ({"steps": ()}, "nonzero and ascending"),
            ({"steps": (0, 64, 512)}, "nonzero and ascending"),
            ({"steps": (64, 64, 512)}, "nonzero and ascending"),
            ({"held": 65}, "held of a is 65 bytes"),
            ({"wanted": 1024}, "wanted of a is 1024 bytes"),
            ({"required": 512, "wanted": 128}, "requires more memory than it wants"),
            ({"held": 64.0}, "integer sizes"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                ElasticAllocation(**{**fields, **changes}).validate()

    def test_a_memory_domain_is_read_by_kind(self):
        self.assertEqual(MemoryDomain.from_json({"kind": "host", "later": 1}), MemoryDomain.host())
        self.assertEqual(
            MemoryDomain.from_json({"kind": "host-pinned", "provider": "cuda"}), MemoryDomain.host_pinned("cuda")
        )
        self.assertEqual(
            MemoryDomain.of_provider("trt", 1).to_json(), {"kind": "provider", "provider": "trt", "device_id": 1}
        )
        for wrong in ({"kind": "cuda"}, {"kind": "host-mapped"}, {"kind": "moon"}, {}):
            with self.subTest(domain=wrong), self.assertRaises(ProtocolError):
                MemoryDomain.from_json(wrong)

    def test_metrics_must_be_numbers_json_can_hold(self):
        Metrics().validate()
        self.assertIsInstance(Metrics(throughput=3).to_json()["throughput"], float)
        for wrong in (
            Metrics(throughput=float("nan")),
            Metrics(queue_depth=-1),
            Metrics(engine_health=256),
            Metrics(batch_size=1.5),
        ):
            with self.subTest(metrics=wrong), self.assertRaises(ValueError):
                wrong.validate()


class Descriptors(unittest.TestCase):
    def descriptor(self, **changes):
        fields = dict(
            backend="b",
            profile="p",
            pack_version="1",
            formats=["gguf"],
            tasks=["generate"],
            capabilities=Capabilities(streaming=True, cancellation=True),
        )
        fields.update(changes)
        return Descriptor.for_pack(**fields)

    def test_what_the_engine_would_refuse(self):
        self.descriptor().validate()
        for changes, message in (
            ({"backend": " "}, "identity must not be empty"),
            ({"formats": []}, "formats contains empty or duplicate"),
            ({"formats": ["gguf", " GGUF "]}, "formats contains empty or duplicate"),
            ({"tasks": [""]}, "tasks contains empty or duplicate"),
            ({"capabilities": Capabilities(streaming=True)}, "streaming requires cancellation"),
            ({"capabilities": Capabilities(memory_reporting=False)}, "missing required"),
            ({"capabilities": Capabilities(batching=1)}, "Capabilities of booleans"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, message):
                self.descriptor(**changes).validate()

    def test_methods_and_capabilities_must_agree(self):
        descriptor = self.descriptor()
        without = Descriptor(**{**descriptor.__dict__, "methods": descriptor.methods - {Method.CANCEL}})
        with self.assertRaisesRegex(ValueError, "cancel declaration disagree"):
            without.validate()
        extra = Descriptor(**{**descriptor.__dict__, "methods": descriptor.methods | {Method.INFER_BATCH}})
        with self.assertRaisesRegex(ValueError, "infer_batch declaration disagree"):
            extra.validate()
        elastic = self.descriptor(capabilities=Capabilities(elastic_memory=True))
        elastic.validate()
        for method in (Method.MEMORY_DEMAND, Method.RESIZE_MEMORY):
            without = Descriptor(**{**elastic.__dict__, "methods": elastic.methods - {method}})
            with self.assertRaisesRegex(ValueError, f"{method.value} declaration disagree"):
                without.validate()

    def test_methods_are_written_in_the_wire_s_order(self):
        methods = self.descriptor(capabilities=Capabilities(kv_participation=True)).to_json()["methods"]
        self.assertEqual(methods, [method.value for method in Method if method.value in methods])
        self.assertEqual(methods[-3:], ["health", "unload", "shutdown"])


if __name__ == "__main__":
    unittest.main()
