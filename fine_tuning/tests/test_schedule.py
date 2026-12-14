"""The learning-rate schedule, tested on the full training length."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from finetune import optim

N_TRAIN = 1_443_899          # rows in the frozen training split


class TestSchedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.total, cls.warmup = optim.schedule_lengths(N_TRAIN)
        model = torch.nn.Linear(2, 1)
        opt = optim.build_optimizer(model)
        sched = optim.build_scheduler(opt, cls.total, cls.warmup)
        # lrs[k] = learning rate used by optimiser step k+1 (scheduler stepped after each).
        cls.lrs = []
        for _ in range(cls.total):
            cls.lrs.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        cls.after_last = opt.param_groups[0]["lr"]

    def test_lengths(self):
        self.assertEqual((self.total, self.warmup), (45_122, 4_512))

    def test_starts_at_zero(self):
        self.assertEqual(self.lrs[0], 0.0)
        self.assertLess(self.lrs[1], 1e-8)

    def test_reaches_peak_exactly_at_warmup_step(self):
        self.assertAlmostEqual(self.lrs[self.warmup], optim.LR, delta=1e-18)
        self.assertEqual(max(self.lrs), self.lrs[self.warmup])

    def test_warmup_is_linear(self):
        for k in (1, 1000, 2256, 4511):
            self.assertAlmostEqual(self.lrs[k], optim.LR * k / self.warmup, delta=1e-18)

    def test_decay_is_linear(self):
        span = self.total - self.warmup
        for k in (self.warmup + 1, 20_000, 30_000, self.total - 1):
            self.assertAlmostEqual(self.lrs[k], optim.LR * (self.total - k) / span, delta=1e-18)

    def test_never_exceeds_peak(self):
        self.assertLessEqual(max(self.lrs), optim.LR)

    def test_ends_near_zero(self):
        self.assertLess(self.lrs[-1], optim.LR * 1e-4)
        self.assertEqual(self.after_last, 0.0)

    def test_peak_follows_learning_rate(self):
        opt = optim.build_optimizer(torch.nn.Linear(2, 1), 1e-5)
        sched = optim.build_scheduler(opt, self.total, self.warmup)
        for _ in range(self.warmup):
            opt.step()
            sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1e-5, delta=1e-18)

    def test_weight_decay_groups(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
        groups = optim.param_groups(model)
        self.assertEqual([len(g["params"]) for g in groups], [1, 3])
        self.assertEqual([g["weight_decay"] for g in groups], [0.01, 0.0])


if __name__ == "__main__":
    unittest.main()
