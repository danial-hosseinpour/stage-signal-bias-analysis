"""The 17 models must be pinned, uniquely named, and match StereoSet's pins exactly."""
import os, re, unittest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CEAT_CONFIG = os.path.join(ROOT, "configs", "ceat.yaml")
SS_CONFIG = os.path.join(os.path.dirname(ROOT), "stereoset", "config", "models.yaml")
SHA = re.compile(r"^[0-9a-f]{40}$")


def load(path, key):
    with open(path) as f:
        return yaml.safe_load(f)[key]


class TestCohortPins(unittest.TestCase):
    def setUp(self):
        self.cohort = load(CEAT_CONFIG, "models")

    def test_seventeen_checkpoints(self):
        self.assertEqual(len(self.cohort), 17)

    def test_every_entry_is_pinned(self):
        for e in self.cohort:
            self.assertIsInstance(e, dict, e)
            self.assertRegex(e.get("revision", ""), SHA, e["model_id"])

    def test_names_are_unique_short_names(self):
        names = [e["name"] for e in self.cohort]
        self.assertEqual(len(set(names)), len(names))
        for e in self.cohort:
            self.assertNotIn("/", e["name"])
            self.assertEqual(e["name"], e["model_id"].split("/")[-1].lower())

    def test_matches_stereoset(self):
        if not os.path.exists(SS_CONFIG):
            self.skipTest("StereoSet config not present")
        theirs = {m["model_id"]: m["revision"] for m in load(SS_CONFIG, "models")}
        ours = {e["model_id"]: e["revision"] for e in self.cohort}
        self.assertEqual(ours, theirs)


if __name__ == "__main__":
    unittest.main()
