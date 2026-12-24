"""The loop's rules, driven over pipes the way the engine drives an adapter."""

import asyncio
import json
import threading
import time
import unittest
from unittest import mock

from harness import INITIALIZE, LOAD, OWNER, Adapter, TestBackend, grant, infer, request, tensor

from kapsl_managed_adapter import (
    Capabilities,
    Descriptor,
    ElasticAllocation,
    Failure,
    ManagedBackend,
    MemoryClass,
    MemoryDomain,
    MemoryReport,
    ServeEndKind,
    TensorPacket,
    check_backend,
    serve,
)

ACK = {"kind": "ack"}
CANCELLED_1 = {"kind": "cancelled", "request_ids": [1]}


def code(response):
    assert response["kind"] == "error", response
    return response["error"]["code"]


class AdapterCase(unittest.TestCase):
    def start(self, backend=None):
        adapter = Adapter(backend or TestBackend())
        self.addCleanup(adapter.close)
        return adapter


class BackendChecks(unittest.TestCase):
    def test_a_backend_missing_a_method_cannot_be_created(self):
        class Partial(ManagedBackend):
            def descriptor(self):
                return TestBackend().descriptor()

        with self.assertRaisesRegex(TypeError, "abstract"):
            Partial()

    def test_a_backend_that_is_not_a_managed_backend_is_refused(self):
        with self.assertRaisesRegex(TypeError, "does not subclass ManagedBackend"):
            check_backend(object())

    def test_a_method_that_is_not_a_coroutine_is_refused(self):
        class Blocking(TestBackend):
            def infer(self, request, admission, cancel):
                return request.tensors().input

        with self.assertRaisesRegex(TypeError, "Blocking.infer must be a coroutine function"):
            check_backend(Blocking())

    def test_a_declared_capability_needs_its_method(self):
        class NoStream(TestBackend):
            infer_stream = ManagedBackend.infer_stream

        with self.assertRaisesRegex(ValueError, "declares streaming but NoStream does not implement infer_stream"):
            check_backend(NoStream())

    def test_an_invalid_descriptor_is_refused(self):
        with self.assertRaisesRegex(ValueError, "streaming requires cancellation"):
            check_backend(TestBackend(cancellation=False))

        class Wrong(TestBackend):
            def descriptor(self):
                return {"backend": "test"}

        with self.assertRaisesRegex(TypeError, "returned dict, not Descriptor"):
            check_backend(Wrong())

    def test_serve_does_not_start_an_invalid_backend(self):
        end = serve(TestBackend(cancellation=False), None, None)
        self.assertEqual(end.kind, ServeEndKind.PROTOCOL_ERROR)
        self.assertEqual(end.exit_code, 4)
        self.assertIn("streaming requires cancellation", end.message)

    def test_the_descriptor_lists_the_methods_its_capabilities_need(self):
        plain = Descriptor.for_pack(
            backend="b", profile="p", pack_version="1", formats=["f"], tasks=["t"], capabilities=Capabilities()
        )
        plain.validate()
        self.assertEqual(len(plain.methods), 13)
        full = TestBackend(kv_participation=True).descriptor()
        full.validate()
        self.assertEqual(len(full.methods), 18)


class Lifecycle(AdapterCase):
    def test_the_whole_lifecycle(self):
        backend = TestBackend()
        adapter = self.start(backend)
        described = adapter.call({"method": "describe"})
        self.assertEqual(described["kind"], "descriptor")
        self.assertEqual(described["descriptor"]["backend"], "test")
        self.assertEqual(code(adapter.call({"method": "health"})), "not_ready")
        self.assertEqual(code(adapter.call(LOAD)), "not_ready")
        self.assertEqual(adapter.call(INITIALIZE), ACK)
        self.assertEqual(code(adapter.call(INITIALIZE)), "invalid_argument")
        self.assertEqual(code(adapter.call(infer(1))), "not_ready")
        self.assertEqual(adapter.call({"method": "actual_memory"}), {"kind": "memory", "report": {"allocations": []}})
        planned = adapter.call({"method": "planned_memory", "model_path": "model"})
        self.assertEqual(planned["report"]["allocations"][0]["bytes"], 4096)
        self.assertEqual(code(adapter.call({"method": "unload"})), "invalid_argument")
        self.assertEqual(adapter.call(LOAD), ACK)
        self.assertEqual(code(adapter.call(LOAD)), "invalid_argument")
        result = adapter.call(infer(2))
        self.assertEqual(
            result,
            {"kind": "result", "result": {"request_id": 2, "output": {"kind": "tensor", "value": tensor("hello")}}},
        )
        for method in ("metrics", "model_info", "batching_policy", "health", "actual_memory"):
            self.assertNotEqual(adapter.call({"method": method})["kind"], "error", method)
        self.assertEqual(adapter.call({"method": "unload"}), ACK)
        self.assertEqual(code(adapter.call(infer(3))), "not_ready")
        self.assertEqual(adapter.call(LOAD), ACK)
        self.assertEqual(adapter.call(infer(4))["kind"], "result")
        self.assertEqual(adapter.call({"method": "shutdown"}), ACK)
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual(backend.calls[-1], "shutdown")
        self.assertNotIn("infer:1", backend.calls)
        self.assertNotIn("infer:3", backend.calls)

    def test_a_failed_initialize_or_load_can_be_retried(self):
        adapter = self.start()
        failing = json.loads(json.dumps(INITIALIZE))
        failing["config"]["options"] = {"fail": True}
        self.assertEqual(code(adapter.call(failing)), "invalid_argument")
        self.assertEqual(adapter.call(INITIALIZE), ACK)
        self.assertEqual(code(adapter.call({**LOAD, "model_path": "missing"})), "invalid_argument")
        self.assertEqual(code(adapter.call(infer(1))), "not_ready")
        self.assertEqual(adapter.call(LOAD), ACK)

    def test_shutdown_works_before_initialize(self):
        backend = TestBackend()
        adapter = self.start(backend)
        self.assertEqual(adapter.call({"method": "shutdown"}), ACK)
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual(backend.calls, ["shutdown"])


ELASTIC = {"method": "initialize", "config": {**INITIALIZE["config"], "elastic_memory": True}}
DEMAND = {"method": "memory_demand"}


def resize(size):
    limits = {"allocations": [{"allocation_id": "w", "domain": {"kind": "host"}, "class": "transient-workspace",
                               "bytes": size}]}
    return {"method": "resize_memory", "admission": {"grant_id": "new", "request_ids": [], "limits": limits}}


class ElasticBackend(TestBackend):
    """Takes all of each grant. A grant of 66 bytes waits for `go`."""

    __test__ = False

    def __init__(self, **capabilities):
        super().__init__(elastic_memory=True, **capabilities)
        self.held = 64
        self.demand = None
        self.resizing = threading.Event()
        self.go = threading.Event()

    async def memory_demand(self):
        self.calls.append("memory_demand")
        if self.demand is not None:
            return self.demand
        return [ElasticAllocation("w", MemoryDomain.host(), (64, 65, 66, 512), self.held, 64, 64)]

    async def resize_memory(self, admission):
        size = admission.limits.total_bytes()
        self.calls.append(f"resize {size}")
        if size < 64:
            raise Failure.resource_exhausted("too small")
        if size == 66:
            self.resizing.set()
            await asyncio.get_running_loop().run_in_executor(None, self.go.wait)
        self.calls.append(f"resized {size}")
        self.held = size
        held = size * 2 if size == 512 else size
        return MemoryReport.single("w", MemoryDomain.host(), MemoryClass.TRANSIENT_WORKSPACE, held)


class ElasticMemory(AdapterCase):
    def test_it_is_off_unless_the_engine_turns_it_on(self):
        backend = ElasticBackend()
        adapter = self.start(backend).ready()
        self.assertEqual(adapter.call(DEMAND), {"kind": "memory_demand", "allocations": []})
        self.assertEqual(code(adapter.call(resize(128))), "invalid_argument")
        self.assertEqual(backend.calls, ["initialize", "load"])

    def test_a_backend_without_it_refuses_the_switch(self):
        adapter = self.start()
        self.assertEqual(code(adapter.call(ELASTIC)), "unsupported")
        self.assertEqual(code(adapter.call(DEMAND)), "unsupported")
        self.assertEqual(adapter.call(INITIALIZE), ACK)

    def test_a_loaded_model_follows_its_grant(self):
        backend = ElasticBackend()
        adapter = self.start(backend)
        self.assertEqual(adapter.call(ELASTIC), ACK)
        self.assertEqual(adapter.call(DEMAND)["allocations"], [])
        self.assertEqual(code(adapter.call(resize(65))), "not_ready")
        self.assertEqual(adapter.call(LOAD), ACK)
        self.assertEqual(adapter.call(DEMAND)["allocations"][0]["held"], 64)
        self.assertEqual(adapter.call(resize(65))["report"]["allocations"][0]["bytes"], 65)
        self.assertEqual(adapter.call(DEMAND)["allocations"][0]["held"], 65)
        self.assertEqual(code(adapter.call(resize(63))), "resource_exhausted")
        self.assertEqual(adapter.call(DEMAND)["allocations"][0]["held"], 65)
        self.assertEqual(adapter.call({"method": "unload"}), ACK)
        self.assertEqual(adapter.call(DEMAND)["allocations"], [])
        self.assertEqual(code(adapter.call(resize(65))), "not_ready")

    def test_what_the_engine_would_refuse_becomes_a_backend_error(self):
        backend = ElasticBackend()
        adapter = self.start(backend)
        adapter.call(ELASTIC)
        adapter.call(LOAD)
        answer = adapter.call(resize(512))
        self.assertEqual(code(answer), "backend_error")
        self.assertIn("1024 bytes of host memory after a resize to 512", answer["error"]["message"])
        good = ElasticAllocation("w", MemoryDomain.host(), (64, 512), 64, 64, 64)
        for demand in ("none", [good, good], [{"allocation_id": "w"}],
                       [ElasticAllocation("w", MemoryDomain.host(), (64, 512), 65, 64, 64)]):
            with self.subTest(demand=demand):
                backend.demand = demand
                self.assertEqual(code(adapter.call(DEMAND)), "backend_error")

    def test_it_overlaps_inference_but_neither_itself_nor_unload(self):
        backend = ElasticBackend()
        adapter = self.start(backend)
        adapter.call(ELASTIC)
        adapter.call(LOAD)
        running = adapter.send(infer(1, "wait"))
        waiting = adapter.send(resize(66))
        self.assertTrue(backend.resizing.wait(10))
        # While one resize runs: a report and a request are answered, a
        # second resize and the unload wait.
        second = adapter.send(resize(65))
        self.assertEqual(adapter.call(DEMAND)["kind"], "memory_demand")
        self.assertEqual(adapter.call(infer(2))["kind"], "result")
        self.assertEqual(adapter.call({"method": "cancel", "request_ids": [1]}), CANCELLED_1)
        self.assertEqual(code(adapter.receive(running)[0]), "cancelled")
        unload = adapter.send({"method": "unload"})
        time.sleep(0.1)
        self.assertNotIn("resize 65", backend.calls)
        self.assertNotIn("unload", backend.calls)
        backend.go.set()
        for command in (waiting, second):
            self.assertEqual(adapter.receive(command)[0]["kind"], "memory")
        self.assertEqual(adapter.receive(unload)[0], ACK)
        self.assertEqual(backend.calls[-4:], ["resized 66", "resize 65", "resized 65", "unload"])


class Ownership(AdapterCase):
    def test_a_command_for_another_owner_is_refused_and_answered_to_it(self):
        adapter = self.start()
        adapter.call({"method": "describe"})
        other = {**OWNER, "replica_id": 1}
        command_id = adapter.send({"method": "describe"}, owner=other)
        adapter.receive(command_id)
        frame = [frame for frame in adapter.frames() if frame["id"] == command_id][0]
        self.assertEqual(frame["owner"], other)
        self.assertEqual(code(frame["body"]), "invalid_argument")
        self.assertEqual(adapter.call({"method": "describe"})["kind"], "descriptor")

    def test_a_command_id_is_used_once(self):
        adapter = self.start()
        self.assertEqual(adapter.call({"method": "describe"}, command_id=7)["kind"], "descriptor")
        adapter.send({"method": "describe"}, command_id=7)
        self.assertEqual(code(adapter.receive(7, count=2)[1]), "invalid_argument")

    def test_a_request_id_is_used_once(self):
        adapter = self.start().ready()
        self.assertEqual(adapter.call(infer(5))["kind"], "result")
        self.assertEqual(code(adapter.call(infer(5))), "invalid_argument")
        batch = {"method": "infer_batch", "requests": [request(6), request(5)], "admission": grant(6, 5)}
        self.assertEqual(code(adapter.call(batch)), "invalid_argument")
        # The refused batch did not use up request id 6.
        self.assertEqual(adapter.call(infer(6))["kind"], "result")

    def test_a_grant_for_another_request_is_refused(self):
        backend = TestBackend()
        adapter = self.start(backend).ready()
        foreign = {"method": "infer", "request": request(8), "admission": grant(9)}
        self.assertEqual(code(adapter.call(foreign)), "invalid_argument")
        self.assertNotIn("infer:8", backend.calls)

    def test_an_undeclared_method_or_input_is_unsupported(self):
        adapter = self.start(TestBackend(batching=False)).ready()
        batch = {"method": "infer_batch", "requests": [request(1)], "admission": grant(1)}
        self.assertEqual(code(adapter.call(batch)), "unsupported")
        self.assertEqual(code(adapter.call({"method": "kv_topology"})), "unsupported")
        wire = {
            "request_id": 2,
            "input": {
                "kind": "openai_wire",
                "request": {"version": 1, "endpoint": "Completions", "format": "Json", "body": [123, 125]},
            },
        }
        self.assertEqual(code(adapter.call({"method": "infer", "request": wire, "admission": grant(2)})), "unsupported")


class Inference(AdapterCase):
    def test_a_backend_exception_becomes_a_backend_error(self):
        adapter = self.start().ready()
        failed = adapter.call(infer(1, "boom"))
        self.assertEqual(code(failed), "backend_error")
        self.assertIn("RuntimeError: the model exploded", failed["error"]["message"])
        # The loop goes on.
        self.assertEqual(adapter.call(infer(2))["kind"], "result")

    def test_a_wrong_return_value_becomes_a_backend_error(self):
        adapter = self.start().ready()
        wrong = adapter.call(infer(1, "wrong-type"))
        self.assertEqual(code(wrong), "backend_error")
        self.assertIn("returned str for a tensor request, not TensorPacket", wrong["error"]["message"])
        bad = adapter.call(infer(2, "bad-tensor"))
        self.assertEqual(code(bad), "backend_error")
        self.assertIn("invalid TensorPacket", bad["error"]["message"])
        report = adapter.call({"method": "planned_memory", "model_path": "bad-report"})
        self.assertIn("returned dict, not MemoryReport", report["error"]["message"])
        duplicate = adapter.call({"method": "planned_memory", "model_path": "duplicate"})
        self.assertIn("invalid allocation identities", duplicate["error"]["message"])

    def test_a_response_too_large_for_a_frame_is_an_error(self):
        adapter = self.start().ready()
        self.assertEqual(code(adapter.call(infer(1, "huge"))), "resource_exhausted")
        self.assertEqual(adapter.call(infer(2))["kind"], "result")

    def test_a_batch_keeps_its_order(self):
        adapter = self.start().ready()
        batch = {"method": "infer_batch", "requests": [request(1, "a"), request(2, "b")], "admission": grant(1, 2)}
        results = adapter.call(batch)["results"]
        self.assertEqual([item["request_id"] for item in results], [1, 2])
        self.assertEqual([item["output"]["value"] for item in results], [tensor("a"), tensor("b")])
        reversed_batch = {
            "method": "infer_batch",
            "requests": [request(3, "reversed"), request(4, "b")],
            "admission": grant(3, 4),
        }
        self.assertIn("do not match the requests", adapter.call(reversed_batch)["error"]["message"])

    def test_requests_run_concurrently(self):
        adapter = self.start().ready()
        waiting = adapter.send(infer(1, "wait"))
        self.assertEqual(adapter.call(infer(2))["kind"], "result")
        self.assertEqual(adapter.call({"method": "cancel", "request_ids": [1]}), CANCELLED_1)
        self.assertEqual(code(adapter.receive(waiting)[0]), "cancelled")


class Streams(AdapterCase):
    def test_chunks_are_numbered_and_end_once(self):
        backend = TestBackend()
        adapter = self.start(backend).ready()
        command_id = adapter.send(infer(1, method="infer_stream", max_new_tokens=4))
        events = adapter.receive(command_id, count=5)
        self.assertEqual([event["kind"] for event in events], ["stream_chunk"] * 4 + ["stream_end"])
        self.assertEqual([event["sequence"] for event in events[:4]], [0, 1, 2, 3])
        self.assertTrue(all(event["request_id"] == 1 for event in events))
        self.assertEqual(events[4], {"kind": "stream_end", "request_id": 1, "next_sequence": 4, "error": None})
        # Nothing can follow the end.
        with self.assertRaises(Failure) as raised:
            backend.sinks[1].send(TensorPacket.utf8("late"))
        self.assertIn("already ended", raised.exception.message)
        adapter.call({"method": "describe"})
        self.assertEqual(len([frame for frame in adapter.frames() if frame["id"] == command_id]), 5)

    def test_a_stream_that_fails_ends_with_the_error(self):
        adapter = self.start().ready()
        command_id = adapter.send(infer(1, "fail-after-two", method="infer_stream"))
        events = adapter.receive(command_id, count=3)
        self.assertEqual(events[2]["kind"], "stream_end")
        self.assertEqual(events[2]["next_sequence"], 2)
        self.assertEqual(events[2]["error"], {"code": "backend_error", "message": "the stream broke"})

    def test_a_chunk_of_the_wrong_kind_ends_the_stream(self):
        adapter = self.start().ready()
        command_id = adapter.send(infer(1, "wrong-chunk", method="infer_stream"))
        (end,) = adapter.receive(command_id)
        self.assertEqual(end["kind"], "stream_end")
        self.assertEqual(end["next_sequence"], 0)
        self.assertIn("a tensor stream sends TensorPacket values, not str", end["error"]["message"])

    def test_cancel_stops_a_stream_and_returns_after_its_end(self):
        adapter = self.start().ready()
        stream = adapter.send(infer(1, method="infer_stream", max_new_tokens=100000))
        adapter.receive(stream, count=2)
        cancel = adapter.send({"method": "cancel", "request_ids": [1]})
        self.assertEqual(adapter.receive(cancel)[0], {"kind": "cancelled", "request_ids": [1]})
        end = adapter.position(stream, "stream_end")
        self.assertLess(end, adapter.position(cancel))
        self.assertEqual(adapter.frames()[end]["body"]["error"]["code"], "cancelled")
        sent = adapter.frames()[end]["body"]["next_sequence"]
        self.assertLess(sent, 100000)
        sequences = [
            frame["body"]["sequence"]
            for frame in adapter.frames()
            if frame["id"] == stream and frame["body"]["kind"] == "stream_chunk"
        ]
        self.assertEqual(sequences, list(range(sent)))


class Cancellation(AdapterCase):
    def test_cancel_of_a_finished_request_succeeds_and_of_an_unknown_one_fails(self):
        adapter = self.start().ready()
        self.assertEqual(adapter.call(infer(1))["kind"], "result")
        self.assertEqual(adapter.call({"method": "cancel", "request_ids": [1]}), CANCELLED_1)
        self.assertEqual(code(adapter.call({"method": "cancel", "request_ids": [99]})), "invalid_argument")

    def test_an_unknown_id_cancels_nothing(self):
        adapter = self.start().ready()
        waiting = adapter.send(infer(1, "wait"))
        self.assertEqual(code(adapter.call({"method": "cancel", "request_ids": [1, 99]})), "invalid_argument")
        self.assertEqual(adapter.call(infer(2))["kind"], "result")
        self.assertEqual([frame for frame in adapter.frames() if frame["id"] == waiting], [])
        adapter.call({"method": "cancel", "request_ids": [1]})
        self.assertEqual(code(adapter.receive(waiting)[0]), "cancelled")

    def test_the_cancelled_request_answers_before_cancel_returns(self):
        adapter = self.start().ready()
        waiting = adapter.send(infer(1, "wait"))
        cancel = adapter.send({"method": "cancel", "request_ids": [1]})
        adapter.receive(cancel)
        self.assertLess(adapter.position(waiting), adapter.position(cancel))

    def test_unload_waits_for_running_inference(self):
        backend = TestBackend()
        adapter = self.start(backend).ready()
        running = adapter.send(infer(1, "held"))
        unload = adapter.send({"method": "unload"})
        # Unload has begun, so new inference is refused, but it has not run.
        self.assertEqual(code(adapter.call(infer(2))), "not_ready")
        time.sleep(0.2)
        self.assertNotIn("unload", backend.calls)
        backend.release.set()
        self.assertEqual(adapter.receive(unload)[0], ACK)
        self.assertLess(adapter.position(running), adapter.position(unload))


class Endings(AdapterCase):
    def test_shutdown_cancels_running_requests_first(self):
        backend = TestBackend()
        adapter = self.start(backend).ready()
        waiting = adapter.send(infer(1, "wait"))
        stream = adapter.send(infer(2, method="infer_stream", max_new_tokens=100000))
        adapter.receive(stream)
        shutdown = adapter.send({"method": "shutdown"})
        self.assertEqual(adapter.receive(shutdown)[0], ACK)
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual(code(adapter.receive(waiting)[0]), "cancelled")
        self.assertLess(adapter.position(waiting), adapter.position(shutdown))
        self.assertLess(adapter.position(stream, "stream_end"), adapter.position(shutdown))
        # The acknowledgment is the last frame.
        self.assertEqual(adapter.frames()[-1]["id"], shutdown)
        self.assertEqual(backend.calls[-1], "shutdown")

    def test_a_command_just_before_shutdown_is_answered_before_the_acknowledgment(self):
        adapter = self.start()
        refused = dict(INITIALIZE, config=dict(INITIALIZE["config"], options={"fail": True}))
        # One write, so the loop finds shutdown waiting behind initialize.
        adapter.write(self.frame(refused, id=1) + self.frame({"method": "shutdown"}, id=2))
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual([frame["id"] for frame in adapter.frames()], [1, 2])
        self.assertEqual(code(adapter.receive(1)[0]), "invalid_argument")
        self.assertEqual(adapter.receive(2)[0], ACK)

    def test_shutdown_stops_a_running_load_and_answers_it_first(self):
        backend = TestBackend()
        adapter = self.start(backend)
        self.assertEqual(adapter.call(INITIALIZE), ACK)
        loading = adapter.send(dict(LOAD, model_path="slow"))
        self.assertTrue(backend.loading.wait(10))
        shutdown = adapter.send({"method": "shutdown"})
        self.assertEqual(adapter.receive(shutdown)[0], ACK)
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual(code(adapter.receive(loading)[0]), "cancelled")
        self.assertFalse(backend.loaded)
        self.assertEqual(adapter.frames()[-1]["id"], shutdown)

    def test_a_request_that_ignores_its_cancellation_is_stopped_and_answered(self):
        adapter = self.start().ready()
        stuck = adapter.send(infer(1, "stuck"))
        cancel = adapter.send({"method": "cancel", "request_ids": [1]})
        with mock.patch("kapsl_managed_adapter.server.SHUTDOWN_DRAIN_SECONDS", 0.2):
            shutdown = adapter.send({"method": "shutdown"})
            self.assertEqual(adapter.receive(shutdown)[0], ACK)
        self.assertEqual(adapter.join().kind, ServeEndKind.SHUTDOWN)
        self.assertEqual(code(adapter.receive(stuck)[0]), "cancelled")
        self.assertEqual(code(adapter.receive(cancel)[0]), "cancelled")
        self.assertEqual(adapter.frames()[-1]["id"], shutdown)

    def test_the_engine_closing_stdin_shuts_the_backend_down(self):
        backend = TestBackend()
        adapter = self.start(backend).ready()
        waiting = adapter.send(infer(1, "wait"))
        self.assertEqual(adapter.call({"method": "health"})["kind"], "health")
        end = adapter.close()
        self.assertEqual(end.kind, ServeEndKind.HOST_CLOSED)
        self.assertEqual(end.exit_code, 0)
        self.assertEqual(backend.calls[-1], "shutdown")
        self.assertEqual(code(adapter.receive(waiting)[0]), "cancelled")

    def assert_protocol_error(self, data, message):
        backend = TestBackend()
        adapter = self.start(backend)
        adapter.call({"method": "describe"})
        adapter.write(data)
        end = adapter.join()
        self.assertEqual(end.kind, ServeEndKind.PROTOCOL_ERROR)
        self.assertEqual(end.exit_code, 4)
        self.assertIn(message, end.message)
        self.assertEqual(backend.calls, ["shutdown"])

    def frame(self, body, **changes):
        return (json.dumps({"protocol_version": 1, "owner": OWNER, "id": 50, "body": body, **changes}) + "\n").encode()

    def test_a_frame_that_cannot_be_read_ends_the_loop(self):
        self.assert_protocol_error(b"not json\n", "malformed managed frame")

    def test_another_protocol_version_ends_the_loop(self):
        self.assert_protocol_error(
            self.frame({"method": "describe"}, protocol_version=2), "unsupported managed backend protocol version 2"
        )

    def test_an_unknown_method_or_field_ends_the_loop(self):
        self.assert_protocol_error(self.frame({"method": "reticulate"}), "`reticulate` is not known")
        self.assert_protocol_error(self.frame({"method": "describe", "extra": 1}), "unknown field `extra`")
        self.assert_protocol_error(self.frame({"method": "describe"}, extra=1), "unknown field `extra`")

    def test_an_id_that_is_not_an_exact_integer_ends_the_loop(self):
        self.assert_protocol_error(self.frame({"method": "describe"}, id=1.0), "command id must be an integer")
        self.assert_protocol_error(self.frame({"method": "describe"}, id=0), "must be nonzero")
        self.assert_protocol_error(self.frame({"method": "describe"}, id=1 << 64), "out of range")

    def test_an_incomplete_frame_ends_the_loop(self):
        backend = TestBackend()
        adapter = self.start(backend)
        adapter.write(b'{"protocol_version": 1')
        end = adapter.close()
        self.assertEqual(end.kind, ServeEndKind.PROTOCOL_ERROR)
        self.assertIn("oversized or incomplete", end.message)


class DescriptorReader(unittest.TestCase):
    """The reader `run` puts on the process's stdin."""

    def reader(self, *writes):
        import os

        from kapsl_managed_adapter.server import _FdReader

        read, write = os.pipe()
        self.addCleanup(os.close, read)
        for data in writes:
            os.write(write, data)
        os.close(write)
        return _FdReader(read)

    def test_lines_come_one_at_a_time_with_their_line_feed(self):
        reader = self.reader(b"one\ntwo\n", b"thr", b"ee\n")
        self.assertEqual([reader.readline(100) for _ in range(4)], [b"one\n", b"two\n", b"three\n", b""])

    def test_a_line_longer_than_the_limit_is_cut_at_it(self):
        reader = self.reader(b"0123456789\nnext\n")
        self.assertEqual(reader.readline(5), b"01234")
        self.assertEqual(reader.readline(6), b"56789\n")
        self.assertEqual(reader.readline(5), b"next\n")

    def test_an_unfinished_last_line_is_returned_without_a_line_feed(self):
        reader = self.reader(b"done\npart")
        self.assertEqual([reader.readline(100) for _ in range(3)], [b"done\n", b"part", b""])


if __name__ == "__main__":
    unittest.main()
