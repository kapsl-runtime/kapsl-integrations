"""The settings: what the code accepts is what the schema says."""

import json
import pathlib
import unittest

from kapsl_managed_adapter import Failure
from kapsl_transformers_adapter.settings import DEFAULT_BATCH_TOKENS, DTYPES, Settings

SCHEMA = json.loads((pathlib.Path(__file__).resolve().parents[1] / "settings-schema.json").read_text(encoding="utf-8"))

ACCEPTED = (
    {},
    {"max_batch_tokens": 1, "max_length": 1},
    *({"dtype": dtype} for dtype in DTYPES),
    {"normalize": False},
)
REFUSED = (
    {"max_batch_tokens": 0},
    {"max_length": -1},
    {"max_length": 1.5},
    {"max_length": True},
    {"max_length": None},
    {"dtype": "int8"},
    {"dtype": ["float16"]},
    {"normalize": 1},
    {"live_resize": True},
)


class SettingsTest(unittest.TestCase):
    def test_accepted(self):
        for options in ACCEPTED:
            with self.subTest(options=options):
                settings = Settings.parse(options)
                for name, value in options.items():
                    self.assertEqual(getattr(settings, name), value)

    def test_refused(self):
        for options in REFUSED:
            with self.subTest(options=options), self.assertRaisesRegex(Failure, "pack settings: "):
                Settings.parse(options)

    def test_the_schema_agrees(self):
        self.assertEqual(set(SCHEMA["properties"]), set(Settings.__dataclass_fields__))
        self.assertEqual(SCHEMA["properties"]["dtype"]["enum"], list(DTYPES))
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        validator = jsonschema.Draft202012Validator(SCHEMA)
        for options in ACCEPTED:
            self.assertTrue(validator.is_valid(options), options)
        for options in REFUSED:
            self.assertFalse(validator.is_valid(options), options)

    def test_a_batch_always_holds_the_longest_text(self):
        self.assertEqual(Settings().batch_tokens("cpu", 512), DEFAULT_BATCH_TOKENS["cpu"])
        self.assertEqual(Settings().batch_tokens("cpu", 8192), 8192)
        self.assertEqual(Settings(max_batch_tokens=600).batch_tokens("cuda", 512), 600)
        with self.assertRaisesRegex(Failure, "lower max_length"):
            Settings(max_batch_tokens=100).batch_tokens("cpu", 512)


if __name__ == "__main__":
    unittest.main()
