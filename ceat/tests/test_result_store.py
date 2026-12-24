import csv
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ceat.result_store import PUBLISHED, write_results
from ceat.schema import CEATResult, CSV_COLUMNS
from test_evaluator import CFG, fake_extraction


class ResultStoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "results" / "measurements.csv"
        self.detail = self.csv.with_suffix(".jsonl")
        self.row = CEATResult(
            model="a", model_id="org/a", checkpoint_stage="pretrained",
            finetuning_seed=None, model_revision="rev", resolved_commit="rev",
            tokenizer_class="test", model_class="test", ceat_test=6, readout="last",
            ces=0.125, ces_variance=0.1, z=0.3, p_one_sided_upstream=0.1,
            p_two_sided=0.2, tau_squared=0.01, q=1.0, df=9,
            n_contexts_per_stimulus=4, n_samples=10, ceat_random_seed=123,
            context_pool="pool", context_pool_sha256="p", context_set_sha256="c")

    def check_pair(self, expected):
        records = [json.loads(line) for line in self.detail.read_text().splitlines()]
        self.assertEqual(records, [r.as_dict() for r in expected])
        with self.csv.open(newline="") as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames, CSV_COLUMNS)
            self.assertEqual(list(reader), [
                {k: "" if r[k] is None else str(r[k]) for k in CSV_COLUMNS} for r in records])

    def test_new_and_identical_repeats(self):
        write_results(self.csv, [self.row, self.row])
        self.check_pair([self.row])
        self.assertEqual(write_results(self.csv, [self.row]), 1)
        self.check_pair([self.row])

    def test_cli_repeated_multiple_extractions(self):
        root = self.csv.parent.parent
        config = root / "config.yaml"
        config.write_text(yaml.safe_dump(dict(CFG, tests=[6, 7, 8])))
        command = [sys.executable, "-B", str(PUBLISHED.parents[1] / "scripts/run_ceat.py"),
                   "--config", str(config), "--out", str(self.csv), "--extraction-dir"]
        for stage, seed in (("pretrained", None), ("finetuned", 42)):
            directory = root / stage
            directory.mkdir()
            fake_extraction(directory, stage, seed)
            command.append(str(directory))
        for _ in range(2):
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        with self.csv.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(self.detail.read_text().splitlines()), 6)

    def test_distinct_measurements(self):
        others = [replace(self.row, model="b", model_id="org/b"),
                  replace(self.row, checkpoint_stage="finetuned", finetuning_seed=42),
                  replace(self.row, ceat_test=7), replace(self.row, ceat_test=8),
                  replace(self.row, readout="mean"), replace(self.row, n_samples=20),
                  replace(self.row, context_set_sha256="other")]
        write_results(self.csv, [self.row])
        write_results(self.csv, others)
        self.check_pair([self.row, *others])

    def test_conflict_requires_explicit_replacement(self):
        other = replace(self.row, ceat_test=8)
        changed = replace(self.row, ces=0.6)
        write_results(self.csv, [self.row, other])
        with self.assertRaises(ValueError):
            write_results(self.csv, [changed])
        self.check_pair([self.row, other])
        write_results(self.csv, [changed], replace=True)
        self.check_pair([changed, other])

    def test_failed_commit_rolls_back(self):
        write_results(self.csv, [self.row])
        original = Path.replace

        def fail_detail(src, target):
            if target == self.detail:
                raise OSError("simulated interruption")
            return original(src, target)

        with patch.object(Path, "replace", fail_detail), self.assertRaises(OSError):
            write_results(self.csv, [replace(self.row, ceat_test=7)])
        self.check_pair([self.row])

    def test_recover_interruption_before_detail_rename(self):
        write_results(self.csv, [self.row])
        self.csv.with_suffix(".jsonl.pending").write_text("unfinished")
        self.csv.write_text("partial")
        write_results(self.csv, [self.row])
        self.check_pair([self.row])

    def test_unpaired_or_inconsistent_files_rejected(self):
        write_results(self.csv, [self.row])
        self.csv.write_text("bad")
        with self.assertRaises(ValueError):
            write_results(self.csv, [self.row])
        self.csv.unlink()
        with self.assertRaises(ValueError):
            write_results(self.csv, [self.row])

    def test_published_files_protected_even_with_replace(self):
        with self.assertRaises(ValueError):
            write_results(PUBLISHED, [self.row], replace=True)
