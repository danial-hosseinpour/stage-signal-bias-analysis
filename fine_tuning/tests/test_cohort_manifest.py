"""The fine-tuning cohort is pinned, and pinned to the same commits as every metric."""
import re
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SHA = re.compile(r"^[0-9a-f]{40}$")


def _pins(models):
    return {m["model_id"]: m["revision"] for m in models}


class TestCohortManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = yaml.safe_load((ROOT / "fine_tuning/config/cohort.yaml").read_text())["models"]

    def test_seventeen_unique_models(self):
        ids = [m["model_id"] for m in self.models]
        self.assertEqual(len(ids), 17)
        self.assertEqual(len(set(ids)), 17)

    def test_names_are_short_lowercase_ids(self):
        names = [m["name"] for m in self.models]
        self.assertEqual(len(set(names)), 17)
        for m in self.models:
            self.assertEqual(m["name"], m["model_id"].split("/")[-1].lower())

    def test_every_revision_is_a_full_commit_sha(self):
        for m in self.models:
            for k in ("revision", "tokenizer_revision"):
                self.assertRegex(m[k], SHA, f"{m['model_id']} {k}")

    def test_tokenizer_pinned_to_same_commit(self):
        for m in self.models:
            self.assertEqual(m["tokenizer_revision"], m["revision"], m["model_id"])

    def test_identical_to_stereoset_and_ceat_pins(self):
        ss = yaml.safe_load((ROOT / "stereoset/config/models.yaml").read_text())
        ce = yaml.safe_load((ROOT / "ceat/configs/ceat.yaml").read_text())
        self.assertEqual(_pins(self.models), _pins(ss["models"]))
        self.assertEqual(_pins(self.models), _pins(ce["models"]))

    def test_matches_compatible_models(self):
        import json
        res = json.loads((ROOT / "model_compatibility/results/compatibility_results.json")
                         .read_text())["results"]
        eligible = {r["model_id"] for r in res if r["overall_category"] == 1}
        self.assertEqual(set(_pins(self.models)), eligible)


if __name__ == "__main__":
    unittest.main()
