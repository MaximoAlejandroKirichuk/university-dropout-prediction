"""Check that every exported profile/model pair agrees with Python inference."""
import json
from pathlib import Path
import unittest

from server import estimate

ROOT = Path(__file__).resolve().parents[1]


class StaticProfileTests(unittest.TestCase):
    def test_export_matches_saved_model_inference_and_inputs(self):
        artifact = json.loads((ROOT / "models.json").read_bytes())
        models = artifact["models"]
        examples = json.loads((ROOT / "examples.json").read_bytes())
        static = json.loads((ROOT / "src/data/profile-estimates.json").read_bytes())
        self.assertEqual(static["positiveClass"], "Dropout")
        self.assertEqual(static["features"], {key: model["features"] for key, model in models.items()})
        self.assertEqual(set(static["profiles"]), {"profile-a", "profile-b"})
        for example in examples:
            fields = dict(zip(models["two-semesters"]["features"], example["values"], strict=True))
            profile = static["profiles"][example["id"]]
            self.assertEqual(profile["inputs"], fields)
            self.assertEqual(set(profile["estimates"]), set(models))
            for key, model in models.items():
                with self.subTest(profile=example["id"], model=key):
                    self.assertEqual(profile["estimates"][key], estimate(model, fields))
