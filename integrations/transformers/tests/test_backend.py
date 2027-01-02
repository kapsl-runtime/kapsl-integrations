"""The backend on tiny models: its answers against the libraries' own, its
refusals, and its life cycle."""

import asyncio
import itertools
import logging
import pathlib
import shutil
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np
import tiny
import torch
from kapsl_managed_adapter import (
    Admission,
    Cancellation,
    DeviceAssignment,
    ErrorCode,
    Failure,
    InferenceRequest,
    Initialize,
    InstanceIdentity,
    MemoryReport,
    NamedTensor,
    Request,
    TensorDtype,
    TensorPacket,
)
from kapsl_transformers_adapter import models
from kapsl_transformers_adapter.backend import TransformersBackend
from kapsl_transformers_adapter.identity import BACKEND, PACK_VERSION
from kapsl_transformers_adapter.memory import Step
from sentence_transformers import CrossEncoder, SentenceTransformer
from torch.profiler import ProfilerActivity, profile
from transformers import BertConfig, BertModel, pipeline

# The test case turns asyncio's debug mode on, which reports slow steps.
logging.getLogger("asyncio").setLevel(logging.ERROR)

OWNER = InstanceIdentity("test-1", 1, 0)
TEXTS = [tiny.sentence(words, words) for words in (3, 1, 28, 9, 9, 17, 2, 30)]


def tensors(first, *others, name="text.{}"):
    """A request; `name` numbers the other inputs from one."""

    def tensor(value):
        if isinstance(value, str):
            return TensorPacket.utf8(value)
        return TensorPacket((len(value),), TensorDtype.INT32, np.array(value, "<i4").tobytes())

    return InferenceRequest(
        tensor(first),
        tuple(NamedTensor(name.format(index + 1), tensor(value)) for index, value in enumerate(others)),
    )


def cosines(left, right):
    return (left * right).sum(1) / np.linalg.norm(left, axis=1) / np.linalg.norm(right, axis=1)


class BackendTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = pathlib.Path(folder.name).resolve()
        cls.numbers = itertools.count()

    def folder(self):
        """A path for a new model."""
        return self.root / f"model-{next(self.numbers)}"

    async def initialized(
        self,
        task,
        settings=None,
        metadata=None,
        profile="cpu",
        devices=None,
        kv_connection=None,
        elastic=False,
        started_by=None,
        named=None,
    ):
        """An initialized backend of the build `profile`. `started_by` is the
        profile of another pack that starts it, and `named` the profile the
        engine names at initialize when that is not the one it should."""
        backend = TransformersBackend(profile, started_by=started_by)
        self.addAsyncCleanup(backend.shutdown)
        manifest = {"task": task}
        if metadata is not None:
            manifest["metadata"] = {task: metadata}
        config = Initialize(
            backend=BACKEND,
            profile=named or started_by or profile,
            pack_version=PACK_VERSION,
            devices=tuple(devices or [DeviceAssignment("cpu", 0)]),
            manifest=manifest,
            options=settings or {},
            kv_connection=kv_connection,
            elastic_memory=elastic,
        )
        await backend.initialize(OWNER, config)
        return backend

    async def loaded(self, weights, task, settings=None, metadata=None):
        backend = await self.initialized(task, settings, metadata)
        await self.load(backend, weights)
        return backend

    async def load(self, backend, weights):
        await backend.load(weights, Admission("model", (), await backend.planned_memory(weights)))

    async def infer(self, backend, request, request_id=1, cancel=None):
        output = await backend.infer(
            Request(request_id, request), Admission("request", (request_id,), MemoryReport()), cancel or Cancellation()
        )
        output.validate()
        self.assertIs(output.dtype, TensorDtype.FLOAT32)
        return np.frombuffer(output.data, "<f4").reshape(output.shape)

    async def refused(self, call, text, code=ErrorCode.INVALID_ARGUMENT):
        with self.assertRaisesRegex(Failure, text) as raised:
            await call
        self.assertIs(raised.exception.code, code)


class EmbedTest(BackendTest):
    async def check(self, weights, settings=None):
        """The vectors are the library's, scaled to length 1."""
        backend = await self.loaded(weights, "embed", settings)
        rows = await self.infer(backend, tensors(*TEXTS))
        expected = SentenceTransformer(str(pathlib.Path(weights).parent), device="cpu").encode(TEXTS)
        self.assertEqual(rows.shape, expected.shape)
        np.testing.assert_allclose(np.linalg.norm(rows, axis=1), 1, rtol=1e-5)
        self.assertGreater(cosines(rows, expected).min(), 0.9999)
        return backend, rows

    async def test_every_pooling_is_the_models_own(self):
        pooled = []
        for pooling in ("cls", "mean", "max"):
            with self.subTest(pooling=pooling):
                pooled.append((await self.check(tiny.embedder(self.folder(), pooling)))[1])
        self.assertLess(cosines(pooled[0], pooled[1]).min(), 0.99)

    async def test_a_dense_layer(self):
        weights = tiny.embedder(self.folder(), "mean", dense=8)
        backend, rows = await self.check(weights)
        self.assertEqual(rows.shape[1], 8)
        info = await backend.model_info()
        self.assertEqual((info.input_names, info.input_dtypes), (("text",), ("string",)))
        self.assertEqual(info.output_shapes, ((-1, 8),))

    async def test_a_dense_layer_in_half_precision(self):
        await self.check(tiny.embedder(self.folder(), "mean", dense=8), {"dtype": "bfloat16"})

    async def test_a_plain_transformers_model_is_averaged(self):
        with self.assertLogs("kapsl_transformers_adapter.models", "WARNING"):
            await self.check(tiny.bert(self.folder()))

    async def test_a_decoder_with_a_chat_template(self):
        backend, _ = await self.check(tiny.qwen(self.folder()))
        await self.refused(self.infer(backend, tensors(tiny.sentence(80))), "the model takes 64")

    async def test_a_model_with_a_default_prompt(self):
        weights = tiny.embedder(self.folder(), "mean", prompts={"document": "w7 w8 "}, default_prompt_name="document")
        backend, _ = await self.check_short(weights)
        await self.refused(self.infer(backend, tensors([5, 6])), "send text and not token IDs")

    async def check_short(self, weights):
        backend = await self.loaded(weights, "embed")
        rows = await self.infer(backend, tensors(*TEXTS[:2]))
        expected = SentenceTransformer(str(pathlib.Path(weights).parent), device="cpu").encode(TEXTS[:2])
        self.assertGreater(cosines(rows, expected).min(), 0.9999)
        return backend, rows

    async def test_a_truncated_dimension(self):
        weights = tiny.embedder(self.folder(), "mean", truncate_dim=12)
        _, rows = await self.check_short(weights)
        self.assertEqual(rows.shape[1], 12)

    async def test_normalize(self):
        weights = tiny.embedder(self.folder())
        expected = SentenceTransformer(str(pathlib.Path(weights).parent), device="cpu").encode(TEXTS)
        for settings, metadata in (({"normalize": False}, None), ({}, {"normalize": False})):
            with self.subTest(settings=settings):
                backend = await self.loaded(weights, "embed", settings, metadata)
                np.testing.assert_allclose(await self.infer(backend, tensors(*TEXTS)), expected, atol=1e-5)
        backend = await self.initialized("embed", metadata={"normalize": "yes"})
        await self.refused(self.load(backend, weights), "metadata.embed.normalize must be true or false")

    async def test_token_ids_are_the_text_they_came_from(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        rows = await self.infer(backend, tensors("w0 w1", [2, 4, 5, 3], "w2"))
        np.testing.assert_allclose(rows[0], rows[1], atol=1e-5)
        for ids in ([64], [-1]):
            with self.subTest(ids=ids):
                await self.refused(self.infer(backend, tensors(ids)), "outside the model's vocabulary of 64")

    async def test_more_texts_than_the_tokenizer_takes_at_once(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        texts = [tiny.sentence(index % 5 + 1, index) for index in range(models.TOKENIZE_AT_ONCE + 10)]
        rows = await self.infer(backend, tensors(*texts))
        self.assertEqual(rows.shape, (len(texts), 32))
        for index in (0, models.TOKENIZE_AT_ONCE - 1, models.TOKENIZE_AT_ONCE, len(texts) - 1):
            alone = await self.infer(backend, tensors(texts[index]))
            self.assertGreater(cosines(rows[index : index + 1], alone).min(), 0.9999)

    async def test_batching_does_not_change_a_vector(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        together = await self.infer(backend, tensors(*TEXTS))
        alone = np.concatenate([await self.infer(backend, tensors(text)) for text in TEXTS])
        self.assertGreater(cosines(together, alone).min(), 0.9999)

    async def test_a_text_that_is_too_long_fails_alone(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        long = self.infer(backend, tensors("w1", tiny.sentence(31)), 2)
        answers = await asyncio.gather(
            self.infer(backend, tensors("w1"), 1), long, self.infer(backend, tensors("w3"), 3), return_exceptions=True
        )
        self.assertIsInstance(answers[1], Failure)
        self.assertIs(answers[1].code, ErrorCode.INVALID_ARGUMENT)
        self.assertIn("a text has 33 tokens and the model takes 32", str(answers[1]))
        self.assertEqual([answers[0].shape, answers[2].shape], [(1, 32), (1, 32)])
        metrics = await backend.metrics()
        metrics.validate()
        self.assertAlmostEqual(metrics.error_rate, 1 / 3)
        self.assertEqual(metrics.prompt_tokens_total, 6)

    async def test_the_length_limit(self):
        # The folder says 20 tokens; the model has 32 positions.
        weights = tiny.embedder(self.folder())
        tiny.edit_json(pathlib.Path(weights).parent / "tokenizer_config.json", model_max_length=20)
        text = tensors(tiny.sentence(25))
        backend = await self.loaded(weights, "embed")
        await self.refused(self.infer(backend, text), "a text has 27 tokens and the model takes 20")
        backend = await self.loaded(weights, "embed", {"max_length": 32})
        self.assertEqual((await self.infer(backend, text)).shape, (1, 32))
        backend = await self.initialized("embed", {"max_length": 33})
        await self.refused(backend.planned_memory(weights), "the model has 32 positions")

    async def test_roberta_has_fewer_positions_than_its_table(self):
        backend = await self.loaded(tiny.roberta(self.folder()), "embed")
        self.assertEqual((await self.infer(backend, tensors(tiny.sentence(30)))).shape, (1, 32))
        await self.refused(self.infer(backend, tensors(tiny.sentence(31))), "the model takes 32")

    async def test_an_answer_too_large_for_one_message(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        backend._model.width = 1_000_000
        await self.refused(self.infer(backend, tensors("w1", "w2")), "send at most 1 at a time")


class RerankTest(BackendTest):
    async def test_the_scores_are_the_librarys(self):
        weights = tiny.classifier(self.folder(), labels=1)
        documents = [tiny.sentence(words, words) for words in (2, 9, 25, 1)]
        backend = await self.loaded(weights, "rerank")
        scores = await self.infer(backend, tensors("w1 w2", *documents, name="document.{}"))
        expected = CrossEncoder(str(pathlib.Path(weights).parent), device="cpu").predict(
            [("w1 w2", document) for document in documents]
        )
        self.assertEqual(scores.shape, (4,))
        np.testing.assert_allclose(scores, expected, atol=1e-5)
        self.assertGreater(np.ptp(scores), 0)

    async def test_refusals(self):
        weights = tiny.classifier(self.folder(), labels=1)
        backend = await self.loaded(weights, "rerank")
        await self.refused(self.infer(backend, tensors("w1")), "a query and at least one document")
        await self.refused(self.infer(backend, tensors([5], [6])), "must be text, not a int32 tensor")
        await self.refused(self.infer(backend, tensors("w1", tiny.sentence(29))), "a query and document have 33 tokens")
        backend = await self.initialized("rerank")
        await self.refused(self.load(backend, tiny.classifier(self.folder(), labels=3)), "this model gives 3")


class ClassifyTest(BackendTest):
    async def test_the_probabilities_are_the_pipelines(self):
        for name, labels, config in (
            ("single", 3, {}),
            ("multi", 3, {"problem_type": "multi_label_classification"}),
            ("one", 1, {}),
            ("regression", 1, {"problem_type": "regression"}),
        ):
            with self.subTest(name):
                weights = tiny.classifier(self.folder(), labels, **config)
                backend = await self.loaded(weights, "classify")
                rows = np.concatenate([await self.infer(backend, tensors(text)) for text in TEXTS])
                judge = pipeline("text-classification", str(pathlib.Path(weights).parent), device="cpu", top_k=None)
                answers = [{row["label"]: row["score"] for row in answer} for answer in judge(TEXTS)]
                expected = [[answer[f"LABEL_{label}"] for label in range(labels)] for answer in answers]
                np.testing.assert_allclose(rows, expected, atol=1e-5)

    async def test_logits_on_request(self):
        weights = tiny.classifier(self.folder())
        logits = await self.infer(await self.loaded(weights, "classify", None, {"apply_softmax": False}), tensors("w1"))
        rows = await self.infer(await self.loaded(weights, "classify"), tensors("w1"))
        np.testing.assert_allclose(torch.softmax(torch.tensor(logits), -1).numpy(), rows, atol=1e-6)
        self.assertNotAlmostEqual(float(logits.sum()), 1.0)

    async def test_a_model_without_a_classifier_is_refused(self):
        # Transformers would give it a random one.
        backend = await self.initialized("classify")
        await self.refused(backend.planned_memory(tiny.bert(self.folder())), "config.json says BertModel")


class LifeCycleTest(BackendTest):
    async def test_memory_is_planned_held_and_given_back(self):
        weights = tiny.embedder(self.folder())
        backend = await self.initialized("embed")
        planned = await backend.planned_memory(weights)
        planned.validate()
        self.assertEqual(await backend.actual_memory(), MemoryReport())
        for _ in range(2):
            await backend.load(weights, Admission("model", (), planned))
            self.assertEqual(await backend.actual_memory(), planned)
            self.assertEqual((await self.infer(backend, tensors("w1"))).shape, (1, 32))
            (await backend.planned_request_memory(Request(1, tensors("w1")))).validate()
            await backend.unload()
            self.assertEqual(await backend.actual_memory(), MemoryReport())
            await self.refused(self.infer(backend, tensors("w1")), "no model is loaded", ErrorCode.NOT_READY)
            await self.refused(backend.model_info(), "no model is loaded", ErrorCode.NOT_READY)

    async def test_a_load_that_fails_holds_nothing(self):
        weights = tiny.embedder(self.folder())
        backend = await self.initialized("embed")
        planned = await backend.planned_memory(weights)
        none = Admission("model", (), MemoryReport())
        await self.refused(backend.load(weights, none), "the grant admits 0", ErrorCode.RESOURCE_EXHAUSTED)
        shutil.rmtree(pathlib.Path(weights).parent / "1_Pooling")
        await self.refused(backend.load(weights, Admission("model", (), planned)), "Transformers cannot use this model")
        self.assertEqual(await backend.actual_memory(), MemoryReport())
        self.assertTrue((await backend.health()).healthy)
        metrics = await backend.metrics()
        metrics.validate()
        self.assertEqual(metrics.memory_usage, 0)

    async def test_a_cancelled_request(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        cancel = Cancellation()
        cancel.cancel()
        await self.refused(self.infer(backend, tensors("w1"), cancel=cancel), "cancelled", ErrorCode.CANCELLED)

    async def test_running_out_of_memory_and_a_failed_gpu(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        forward = backend._model.forward

        def fail(error):
            def call(batch):
                raise error

            backend._model.forward = call

        fail(torch.OutOfMemoryError("CUDA out of memory"))
        await self.refused(
            self.infer(backend, tensors("w1")), "more GPU memory than was planned", ErrorCode.RESOURCE_EXHAUSTED
        )
        self.assertTrue((await backend.health()).healthy)
        fail(torch.cuda.AcceleratorError("CUDA error: device-side assert triggered", 1))
        await self.refused(self.infer(backend, tensors("w1")), "the GPU failed", ErrorCode.BACKEND_ERROR)
        self.assertFalse((await backend.health()).healthy)
        backend._model.forward = forward
        await self.refused(self.infer(backend, tensors("w1")), "the GPU failed", ErrorCode.BACKEND_ERROR)

    async def test_an_output_that_is_not_finite(self):
        backend = await self.loaded(tiny.embedder(self.folder()), "embed")
        backend._model.forward = lambda batch: np.full((len(batch), 32), np.nan, np.float32)
        await self.refused(self.infer(backend, tensors("w1")), "set the pack setting dtype", ErrorCode.BACKEND_ERROR)

    async def test_what_initialize_refuses(self):
        cuda = [DeviceAssignment("cuda", 0)]
        for text, arguments in (
            ("the package's task is 'generate'", {"task": "generate"}),
            ("the package's task is None", {"task": None}),
            ("unknown setting `gpu`", {"task": "embed", "settings": {"gpu": 1}}),
            ("normalize is for `embed`", {"task": "rerank", "settings": {"normalize": True}}),
            ("runs on one cpu device", {"task": "embed", "devices": cuda}),
            ("runs on one cuda device", {"task": "embed", "devices": cuda * 2, "profile": "cu130"}),
        ):
            with self.subTest(text):
                await self.refused(self.initialized(**arguments), text)
        await self.refused(
            self.initialized("embed", kv_connection={"live_resize": {"enabled": True}}),
            "has no KV cache to resize",
            ErrorCode.UNSUPPORTED,
        )

    async def test_another_pack_may_start_the_adapter(self):
        # The pack that runs the cpu build in its container image starts this
        # adapter, and the engine knows the adapter by that pack's profile.
        backend = await self.initialized("embed", started_by="cpu-container")
        self.assertEqual(backend.descriptor().profile, "cpu-container")
        # It is still the cpu build.
        await self.refused(
            self.initialized("embed", started_by="cpu-container", devices=[DeviceAssignment("cuda", 0)]),
            "runs on one cpu device",
        )
        # And no longer the pack it was installed from.
        await self.refused(
            self.initialized("embed", started_by="cpu-container", named="cpu"),
            f"this adapter is {BACKEND}/cpu-container",
        )

    async def test_code_in_the_model_folder_is_never_run(self):
        weights = tiny.bert(self.folder())
        root = pathlib.Path(weights).parent
        (root / "evil.py").write_text(f"open({str(root / 'ran')!r}, 'w')\n", encoding="utf-8")
        backend = await self.initialized("embed")
        tiny.edit_json(
            root / "config.json",
            model_type="evil",
            auto_map={"AutoConfig": "evil.Config", "AutoModel": "evil.Model"},
        )
        await self.refused(backend.planned_memory(weights), "Python code in its folder", ErrorCode.UNSUPPORTED)
        tiny.edit_json(root / "config.json", model_type="bert", auto_map={})
        (root / "modules.json").write_text(
            '[{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},'
            ' {"idx": 1, "name": "1", "path": "", "type": "evil.Pooling"}]',
            encoding="utf-8",
        )
        with self.assertRaises(Failure):
            await self.load(backend, weights)
        self.assertFalse((root / "ran").exists())


class ElasticMemoryTest(BackendTest):
    """The engine moves a loaded model between the steps of its plan."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.weights = tiny.embedder(cls.root / "grows", sizes=tiny.GROWS)

    async def start(self, settings=None):
        backend = await self.initialized("embed", settings or {"max_batch_tokens": 8192}, elastic=True)
        self.planned = await backend.planned_memory(self.weights)
        await backend.load(self.weights, Admission("model", (), self.planned))
        return backend

    def grant(self, backend, step):
        return Admission("resized", (), backend._plan.report(OWNER, step))

    async def demand(self, backend):
        (row,) = await backend.memory_demand()
        row.validate()
        return row

    async def long_request(self, backend):
        """A request that has begun to wait for the middle step."""
        request = asyncio.ensure_future(self.infer(backend, tensors(tiny.sentence(3000)), 1))
        while (await self.demand(backend)).required != backend._plan.steps[1].workspace:
            await asyncio.sleep(0.01)
        return request

    async def test_a_model_starts_at_its_smallest_step(self):
        fixed = await self.initialized("embed", {"max_batch_tokens": 8192})
        most = await fixed.planned_memory(self.weights)
        backend = await self.start()
        steps = backend._plan.steps
        self.assertEqual([step.tokens for step in steps], [2048, 4096, 8192])
        self.assertEqual(self.planned, backend._plan.report(OWNER, steps[0]))
        self.assertEqual(await backend.actual_memory(), self.planned)
        # Without the switch, the plan is the largest.
        self.assertEqual(most, backend._plan.report(OWNER, steps[-1]))
        row = await self.demand(backend)
        self.assertEqual((row.held, row.required, row.wanted), (steps[0].workspace,) * 3)
        # And it starts there again.
        await backend.resize_memory(self.grant(backend, steps[-1]))
        await backend.unload()
        self.assertEqual(await backend.actual_memory(), MemoryReport())
        await backend.load(self.weights, Admission("model", (), self.planned))
        self.assertEqual((await self.demand(backend)).held, steps[0].workspace)

    async def test_the_answers_are_the_same_at_every_step(self):
        backend = await self.start()
        texts = [tiny.sentence(words, words) for words in (3, 900, 40, 1500, 1, 900, 700, 2)]
        answers = []
        small, middle, large = backend._plan.steps
        for step in (small, middle, large, small, large, middle):
            report = await backend.resize_memory(self.grant(backend, step))
            self.assertEqual(report, backend._plan.report(OWNER, step))
            self.assertEqual(await backend.actual_memory(), report)
            self.assertEqual((await backend.metrics()).memory_usage, backend._plan.weights + step.workspace)
            answers.append(await self.infer(backend, tensors(*texts)))
            row = await self.demand(backend)
            self.assertEqual((row.held, row.required), (step.workspace, small.workspace))
            self.assertEqual(row.wanted, large.workspace)
        for answer in answers[1:]:
            self.assertGreater(cosines(answer, answers[0]).min(), 0.9999)

    async def test_a_long_text_waits_for_memory_and_short_ones_do_not(self):
        backend = await self.start()
        small, middle, large = backend._plan.steps
        long = await self.long_request(backend)
        self.assertEqual((await self.infer(backend, tensors("w1"), 2)).shape, (1, 32))
        row = await self.demand(backend)
        self.assertEqual((row.held, row.required), (small.workspace, middle.workspace))
        self.assertFalse(long.done())
        await backend.resize_memory(self.grant(backend, middle))
        answer = await long
        await backend.resize_memory(self.grant(backend, large))
        again = await self.infer(backend, tensors(tiny.sentence(3000)), 3)
        self.assertGreater(cosines(answer, again).min(), 0.9999)

    async def test_a_resize_waits_for_the_batch_that_runs(self):
        backend = await self.start()
        small, middle, large = backend._plan.steps
        await backend.resize_memory(self.grant(backend, large))
        forward, started, go = backend._model.forward, threading.Event(), threading.Event()
        self.addCleanup(go.set)

        def held(batch):
            started.set()
            go.wait(10)
            return forward(batch)

        backend._model.forward = held
        request = asyncio.ensure_future(self.infer(backend, tensors(tiny.sentence(3000))))
        await asyncio.get_running_loop().run_in_executor(None, started.wait, 10)
        resize = asyncio.ensure_future(backend.resize_memory(self.grant(backend, small)))
        await asyncio.sleep(0.05)
        self.assertFalse(resize.done())
        self.assertEqual((await self.demand(backend)).held, large.workspace)
        self.assertEqual(await backend.actual_memory(), backend._plan.report(OWNER, large))
        go.set()
        self.assertEqual((await request).shape, (1, 32))
        self.assertEqual(await resize, self.planned)

    async def test_a_grant_between_two_steps_and_one_below_all(self):
        backend = await self.start()
        small, middle, large = backend._plan.steps
        between = Step(0, large.workspace - 1)
        self.assertEqual(await backend.resize_memory(self.grant(backend, between)), backend._plan.report(OWNER, middle))
        below = Step(0, small.workspace - 1)
        await self.refused(
            backend.resize_memory(self.grant(backend, below)), "the grant admits", ErrorCode.RESOURCE_EXHAUSTED
        )
        self.assertEqual((await self.demand(backend)).held, middle.workspace)

    async def test_a_step_that_does_not_fit_is_not_taken(self):
        backend = await self.start()
        small, middle, large = backend._plan.steps
        long = await self.long_request(backend)
        with mock.patch.object(backend._model, "try_batches", side_effect=torch.OutOfMemoryError("CUDA is full")):
            await self.refused(
                backend.resize_memory(self.grant(backend, large)), "CUDA is full", ErrorCode.RESOURCE_EXHAUSTED
            )
        self.assertEqual(await backend.actual_memory(), self.planned)
        self.assertEqual((await self.infer(backend, tensors("w1"), 2)).shape, (1, 32))
        self.assertFalse(long.done())
        await backend.resize_memory(self.grant(backend, middle))
        self.assertEqual((await long).shape, (1, 32))

    async def test_what_pytorch_is_told_on_a_gpu(self):
        backend = await self.start()
        small, middle, large = backend._plan.steps
        weights, total = backend._plan.weights, 1 << 34
        calls, kept = [], [0]

        def limit(fraction, device):
            calls.append(("limit", round(fraction * total) - weights))

        # With what the backend reports meanwhile: the larger step of the two.
        def empty():
            calls.append(("empty", backend._held.workspace))

        def try_batches(shapes):
            calls.append((shapes, backend._held.workspace))

        gpu = types.SimpleNamespace(total_memory=total)
        backend._cuda_device = 0
        backend._model.try_batches = try_batches
        with (
            mock.patch.object(torch.cuda, "is_initialized", lambda: True),
            mock.patch.object(torch.cuda, "get_device_properties", lambda device: gpu),
            mock.patch.object(torch.cuda, "set_per_process_memory_fraction", limit),
            mock.patch.object(torch.cuda, "empty_cache", empty),
            mock.patch.object(torch.cuda, "memory_reserved", lambda device: kept[0]),
        ):
            # Larger: allowed, tried with the largest batches, then used.
            await backend.resize_memory(self.grant(backend, large))
            self.assertEqual(calls, [("limit", large.workspace), ([(2, 4096), (256, 32)], large.workspace)])
            # Smaller, and PyTorch keeps too much: as it was.
            calls.clear()
            kept[0] = weights + small.workspace + 1
            await self.refused(
                backend.resize_memory(self.grant(backend, small)), "PyTorch still holds", ErrorCode.RESOURCE_EXHAUSTED
            )
            emptied = ("empty", large.workspace)
            self.assertEqual(calls, [("limit", small.workspace), emptied, ("limit", large.workspace), emptied])
            self.assertEqual((await self.demand(backend)).held, large.workspace)
            # Smaller, and it fits.
            calls.clear()
            kept[0] -= 1
            await backend.resize_memory(self.grant(backend, small))
            self.assertEqual(calls, [("limit", small.workspace), emptied])
            # A GPU that fails while it is tried is left alone.
            calls.clear()
            backend._model.try_batches = mock.Mock(side_effect=torch.cuda.AcceleratorError("CUDA error", 1))
            await self.refused(
                backend.resize_memory(self.grant(backend, middle)), "the GPU failed", ErrorCode.BACKEND_ERROR
            )
            self.assertEqual(calls, [("limit", middle.workspace)])
            self.assertFalse((await backend.health()).healthy)
            self.assertEqual((await self.demand(backend)).held, small.workspace)
            await backend.unload()


class PlanTest(BackendTest):
    """The plan is made from the model's own code, without its weights."""

    def bert(self, **changes):
        sizes = {**tiny.SIZES, "max_position_embeddings": 40960, **changes}
        with torch.device("meta"):
            return BertModel(BertConfig(**sizes)).eval()

    async def test_the_default_length_is_bounded(self):
        self.assertEqual(models.length_limit(self.bert(), None), 8192)
        self.assertEqual(models.length_limit(self.bert(), 40960), 40960)
        self.assertEqual(models.length_limit(self.bert(max_position_embeddings=512), None), 512)

    async def test_the_peak_is_what_pytorch_allocates(self):
        sizes = {"hidden_size": 128, "intermediate_size": 512, "max_position_embeddings": 512}
        model = BertModel(BertConfig(**{**tiny.SIZES, **sizes})).eval()
        for texts, length in ((8, 128), (64, 16)):
            ids = torch.full((texts, length), 5)
            mask = torch.ones_like(ids)
            mask[-1, -1] = 0
            with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU], profile_memory=True) as run:
                model(input_ids=ids, attention_mask=mask)
            events = [event for event in run.profiler.kineto_results.events() if event.name() == "[memory]"]
            held = itertools.accumulate(event.nbytes() for event in sorted(events, key=lambda event: event.start_ns()))
            real = max(held)
            planned = models.batch_peak(self.bert(hidden_size=128, intermediate_size=512), [(texts, length)])
            self.assertGreaterEqual(planned, 0.99 * real)
            self.assertLess(planned, 1.15 * real)

    async def test_stored_attention_is_counted(self):
        fused = models.batch_peak(self.bert(), [(4, 256)])
        stored = models.batch_peak(self.bert(attn_implementation="eager"), [(4, 256)])
        # Scores for every pair of tokens, in each of the four heads.
        self.assertGreater(stored, fused + 4 * 4 * 256 * 256 * 4)

    async def test_a_model_that_cannot_be_planned_is_refused(self):
        empty = self.bert()
        empty.forward = lambda input_ids, attention_mask: input_ids.max().item()
        with self.assertRaisesRegex(Failure, "the memory a bert model needs cannot be planned"):
            models.batch_peak(empty, [(1, 8)])

    async def test_the_batches_a_gpu_is_warmed_up_with(self):
        model = (await self.loaded(tiny.embedder(self.folder()), "embed"))._model
        for texts, length, lengths in ((4, 32, [32, 32, 32, 31]), (1, 32, [32]), (2, 1, [1, 1])):
            batch = model.batch_of(texts, length)
            self.assertEqual([len(features["input_ids"]) for features in batch], lengths)
            self.assertEqual(model.forward(batch).shape, (texts, 32))


if __name__ == "__main__":
    unittest.main()
