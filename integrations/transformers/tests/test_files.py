"""The model folder checks and the memory plan, on files made by hand."""

import json
import pathlib
import tempfile
import unittest

from kapsl_managed_adapter import Admission, Failure, InstanceIdentity, MemoryDomain
from kapsl_transformers_adapter.files import ModelFiles
from kapsl_transformers_adapter.memory import (
    CUDA_CONTEXT_BYTES,
    HOST_PROCESS_BYTES,
    MIB,
    WORKSPACE_MIN_BYTES,
    Plan,
    Step,
    check_admission,
    run_dtype,
    step_tokens,
    weight_bytes,
)

OWNER = InstanceIdentity("test-1", 1, 0)
SIZES = {"F32": 4, "F16": 2, "BF16": 2, "I64": 8, "F8_E4M3": 1}


def report(device, weights, workspace):
    step = Step(64, workspace)
    return Plan(device, weights, (step,)).report(OWNER, step)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def write_weights(path, **tensors):
    """A SafeTensors file; each tensor is (type, shape)."""
    header, end = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape) in tensors.items():
        size = SIZES[dtype]
        for dimension in shape:
            size *= dimension
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [end, end + size]}
        end += size
    encoded = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + bytes(end))
    return path


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = pathlib.Path(folder.name).resolve()

    def model(self, folder=None, **tensors):
        folder = folder or self.root
        write_json(folder / "config.json", {"model_type": "bert"})
        return write_weights(folder / "model.safetensors", **(tensors or {"a": ("F32", [4, 8])}))


class FilesTest(Folder):
    def test_a_plain_model(self):
        files = ModelFiles.find(str(self.model(a=("F32", [4, 8]), b=("I64", [3]), scalar=("F32", []))))
        self.assertEqual((files.root, files.transformer), (self.root, self.root))
        self.assertEqual(list(files.tensors()), [("F32", 32), ("I64", 3), ("F32", 1)])

    def test_shards(self):
        self.model().unlink()
        for shard in ("model-1.safetensors", "model-2.safetensors"):
            write_weights(self.root / shard, a=("F32", [2]))
        index = {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors", "c": "model-1.safetensors"}}
        write_json(self.root / "model.safetensors.index.json", index)
        files = ModelFiles.find(str(self.root / "model-1.safetensors"))
        self.assertEqual(len(files.weights), 2)
        (self.root / "model-2.safetensors").unlink()
        with self.assertRaisesRegex(Failure, "model-2.safetensors, which is not in the folder"):
            ModelFiles.find(str(self.root / "model-1.safetensors"))

    def test_the_modules_of_a_sentence_transformers_model(self):
        weights = self.model()
        modules = [{"path": ""}, {"path": "1_Pooling"}, {"path": "2_Dense"}]
        write_json(self.root / "modules.json", modules)
        write_weights(self.root / "2_Dense" / "model.safetensors", w=("F32", [5]))
        self.assertEqual(sum(count for _, count in ModelFiles.find(str(weights)).tensors()), 37)

    def test_an_older_model_with_its_transformer_in_a_folder(self):
        weights = self.model(self.root / "0_Transformer")
        write_json(self.root / "modules.json", [{"path": "0_Transformer"}, {"path": "1_Pooling"}])
        files = ModelFiles.find(str(weights))
        self.assertEqual((files.root, files.transformer), (self.root, self.root / "0_Transformer"))

    def test_refusals(self):
        weights = self.model()
        other = write_weights(self.root / "other.safetensors", a=("F32", [1]))
        with self.assertRaisesRegex(Failure, "other.safetensors is not what Transformers loads"):
            ModelFiles.find(str(other))
        with self.assertRaisesRegex(Failure, "is not a SafeTensors file"):
            ModelFiles.find(str(self.root / "missing.safetensors"))
        with self.assertRaisesRegex(Failure, "is not a SafeTensors file"):
            ModelFiles.find(str(self.root / "config.json"))
        for content in (b"", b"not a header at all", (3).to_bytes(8, "little") + b"[1]"):
            weights.write_bytes(content)
            with self.subTest(content=content), self.assertRaisesRegex(Failure, "is not a SafeTensors file"):
                list(ModelFiles.find(str(weights)).tensors())
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(Failure, "not a Transformers model config"):
            ModelFiles.find(str(weights))

    def test_pickled_weights_are_refused(self):
        weights = self.model()
        write_json(self.root / "modules.json", [{"path": ""}, {"path": "2_Dense"}])
        (self.root / "2_Dense").mkdir()
        (self.root / "2_Dense" / "pytorch_model.bin").write_bytes(b"pickle")
        with self.assertRaisesRegex(Failure, "is a pickle file"):
            ModelFiles.find(str(weights))

    def test_a_module_outside_the_model_is_refused(self):
        weights = self.model(self.root / "model")
        write_json(self.root / "model" / "modules.json", [{"path": ""}, {"path": "../elsewhere"}])
        with self.assertRaisesRegex(Failure, "a folder outside the model"):
            ModelFiles.find(str(weights))


class MemoryTest(Folder):
    def test_the_type_the_weights_run_in(self):
        half = ModelFiles.find(str(self.model(a=("BF16", [64]), b=("F32", [4]), c=("I64", [500]))))
        self.assertEqual(run_dtype(half, "auto", "cuda"), "bfloat16")
        self.assertEqual(run_dtype(half, "auto", "cpu"), "float32")
        self.assertEqual(run_dtype(half, "float16", "cpu"), "float16")
        self.assertEqual(weight_bytes(half, "bfloat16"), 2 * 68 + 8 * 500)
        self.assertEqual(weight_bytes(half, "float32"), 4 * 68 + 8 * 500)

    def test_quantized_weights_are_refused(self):
        files = ModelFiles.find(str(self.model(a=("F8_E4M3", [4]))))
        with self.assertRaisesRegex(Failure, "tensors of type F8_E4M3"):
            weight_bytes(files, "float32")

    def test_the_workspace_has_a_margin_and_a_least_size(self):
        margin = WORKSPACE_MIN_BYTES + 500 * MIB
        self.assertEqual(Plan.of(None, 5, [(64, 1000 * MIB)]), Plan(None, 5, (Step(64, 1000 * MIB + margin),)))
        self.assertEqual(Plan.of(None, 5, [(64, 0)]).steps, (Step(64, WORKSPACE_MIN_BYTES),))

    def test_the_plan_has_room_for_what_pytorch_took_on_a_gpu(self):
        # Weights, tensors of the largest batch, and what the allocator took
        # in all, in MiB: MiniLM-L6 as `embed`, an MS MARCO MiniLM-L6 as
        # `rerank` and a DistilBERT as `classify`, on an RTX 3090.
        for weights, tensors, taken in ((87, 272, 538), (87, 272, 474), (255, 536, 998)):
            with self.subTest(taken=taken):
                plan = Plan.of(0, weights * MIB, [(16384, tensors * MIB)])
                self.assertGreaterEqual(plan.weights + plan.steps[-1].workspace, taken * MIB)

    def test_the_steps_of_elastic_memory(self):
        for tokens, elastic, steps in (
            (16384, True, [2048, 4096, 8192, 16384]),
            (5000, True, [2048, 4096, 5000]),
            (2048, True, [2048]),
            (512, True, [512]),
            (16384, False, [16384]),
        ):
            with self.subTest(tokens=tokens, elastic=elastic):
                self.assertEqual(step_tokens(tokens, elastic), steps)
        # Two that need the same are one, and a step has room for the
        # batches of those below it.
        peaks = [(1, 20 * MIB), (2, 20 * MIB), (4, 100 * MIB), (8, 90 * MIB), (16, 200 * MIB)]
        steps = [Step(tokens, WORKSPACE_MIN_BYTES + size * MIB) for tokens, size in ((2, 30), (8, 150), (16, 300))]
        self.assertEqual(Plan.of(None, 5, peaks).steps, tuple(steps))

    def test_the_demand(self):
        steps = (Step(2048, 100), Step(4096, 200), Step(8192, 400))
        for required, wanted, expected in ((0, 0, (100, 100)), (2048, 2049, (100, 200)), (4097, 8192, (400, 400))):
            with self.subTest(required=required, wanted=wanted):
                row = Plan(3, 1000, steps).demand(OWNER, steps[1], required, wanted)
                row.validate()
                self.assertEqual((row.domain, row.steps), (MemoryDomain.cuda(3), (100, 200, 400)))
                self.assertEqual((row.held, row.required, row.wanted), (200, *expected))

    def test_the_report(self):
        host, device = MemoryDomain.host(), MemoryDomain.cuda(3)
        gpu = report(3, 1000, 200)
        gpu.validate()
        self.assertEqual(gpu.bytes_for_domain(device), 1200 + CUDA_CONTEXT_BYTES)
        self.assertEqual(gpu.bytes_for_domain(host), HOST_PROCESS_BYTES["cuda"])
        cpu = report(None, 1000, 200)
        cpu.validate()
        self.assertEqual(cpu.total_bytes(), cpu.bytes_for_domain(host))
        self.assertEqual(cpu.total_bytes(), 1200 + HOST_PROCESS_BYTES["cpu"])

    def test_a_load_stays_inside_its_grant(self):
        plan = report(0, 1000, 200)
        check_admission(plan, Admission("grant", (), plan))
        with self.assertRaisesRegex(Failure, "on cuda:0 and the grant admits"):
            check_admission(plan, Admission("grant", (), report(0, 1000, 100)))
        with self.assertRaisesRegex(Failure, "the grant admits 0"):
            check_admission(plan, Admission("grant", (), report(1, 1000, 200)))


if __name__ == "__main__":
    unittest.main()
