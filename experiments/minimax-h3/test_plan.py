"""Offline checks for the benchmark manifest and preset boundaries."""
import csv
from pathlib import Path
import unittest

from presets import E5M3, P512, matrix, options


class PlanTest(unittest.TestCase):
    def test_inventory(self):
        plan = list(matrix())
        self.assertEqual(len(plan), 59)
        self.assertEqual(len(set(plan)), 59)
        path = Path(__file__).with_name("runs.csv")
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(plan))
        self.assertEqual({(r["backend"], int(r["case"]), int(r["frames"])) for r in rows},
                         set(plan))
        self.assertEqual(len({r["mp4_sha256"] for r in rows}), 59)
        self.assertEqual({r["seed"] for r in rows}, {"1101"})

    def test_p512(self):
        self.assertEqual([r for r in matrix() if r[0] == P512], [(P512, 33, 243)])
        self.assertEqual(options(P512), dict(options("pv"), pg=512, sync=True,
                                             fixed_max_p=None, fused=True, rowbf=True, num_stages=1))

    def test_controls(self):
        for name in E5M3:
            cfg = options(name)
            self.assertEqual(cfg["mma_accumulator"], "bf16-emulated-k64")
            self.assertEqual(cfg["row_sum_group_tiles"], 16)
            self.assertEqual(cfg["p_normalization"], cfg["value_smoothing_global"])
        for suffix in ("", "-no-q"):
            self.assertEqual(options("hmt-pv" + suffix),
                             dict(options("pv" + suffix), qk_hadamard=True))
        for name in ("pv", "hmt-pv"):
            self.assertEqual(options(name + "-no-q"), dict(options(name), q_smooth=False))


if __name__ == "__main__":
    unittest.main()
