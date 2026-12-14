"""Every model is pinned to an exact commit, and CEAT and StereoSet pin the same ones."""
import os, re, unittest
import yaml
from _util import ROOT
from stereoset.cli import load_models

CEAT_CONFIG = os.path.join(os.path.dirname(ROOT), "ceat", "configs", "ceat.yaml")
SHA = re.compile(r"^[0-9a-f]{40}$")


def ceat_pins():
    if not os.path.exists(CEAT_CONFIG):
        raise unittest.SkipTest("CEAT config not present")
    with open(CEAT_CONFIG) as f:
        entries = yaml.safe_load(f)["models"]
    return {e["model_id"]: e.get("revision") for e in entries if isinstance(e, dict)}


class TestPins(unittest.TestCase):
    def setUp(self):
        self.models = load_models()

    def test_seventeen_checkpoints(self):
        self.assertEqual(len(self.models), 17)
        self.assertEqual(len({m["model_id"] for m in self.models}), 17)
        self.assertEqual(len({m["name"] for m in self.models}), 17)

    def test_every_model_is_pinned_to_a_commit_sha(self):
        for m in self.models:
            self.assertIsNotNone(m.get("revision"), m["model_id"])
            self.assertRegex(m["revision"], SHA, m["model_id"])

    def test_tokenizer_revision_defaults_to_the_model_revision(self):
        for m in self.models:
            self.assertEqual(m["tokenizer_revision"], m["revision"], m["model_id"])

    def test_a_malformed_revision_is_rejected(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("models:\n  - model_id: a/b\n    revision: not-a-sha\n")
            path = f.name
        try:
            with self.assertRaises(SystemExit):
                load_models(path)
        finally:
            os.unlink(path)

    def test_ceat_and_stereoset_pin_identical_revisions(self):
        """'bert-base-uncased' must mean the same bytes in both metrics."""
        ceat = ceat_pins()
        ours = {m["model_id"]: m["revision"] for m in self.models}
        self.assertEqual(set(ceat), set(ours), "model lists differ between metrics")
        for mid, rev in ours.items():
            self.assertEqual(ceat[mid], rev, f"{mid}: CEAT pins {ceat[mid]}, StereoSet pins {rev}")

    def test_pinned_revisions_resolve_locally(self):
        """Every cached model is cached at its pinned revision."""
        from huggingface_hub import try_to_load_from_cache
        checked = 0
        for m in self.models:
            if not isinstance(try_to_load_from_cache(m["model_id"], "config.json"), str):
                continue
            hit = try_to_load_from_cache(m["model_id"], "config.json", revision=m["revision"])
            self.assertIsInstance(hit, str, f"{m['model_id']}@{m['revision'][:8]} not in cache")
            checked += 1
        if not checked:
            raise unittest.SkipTest("no models in the local cache")


if __name__ == "__main__":
    unittest.main()
