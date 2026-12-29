"""Offline checks for the benchmark manifest and preset boundaries."""
import csv
import json
import tempfile
from provenance import snapshot, verified_source
from pathlib import Path
import unittest

from presets import p512_plan, P512_OFF, p512_off_plan, E5M3, P512, V_ONLY, matrix, options, v_only_plan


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
        self.assertEqual(set(p512_plan()), {(P512, i, n) for _, i, n in v_only_plan()})
        self.assertEqual([r for r in matrix() if r[0] == P512], [(P512, 33, 243)])
        self.assertEqual(options(P512), dict(options("pv"), pg=512, sync=True,
                                             fixed_max_p=None, fused=True, rowbf=True, num_stages=1))

    def test_p512_no_q(self):
        self.assertEqual(options(P512_OFF), dict(options(P512), q_smooth=False))
        self.assertEqual(len(set(p512_off_plan())), 9)
        self.assertTrue(set(p512_off_plan()).isdisjoint(matrix()))

    def test_v_only(self):
        plan = list(v_only_plan())
        self.assertEqual(len(plan), 9)
        self.assertTrue(set(plan).isdisjoint(matrix()))
        self.assertEqual(set(plan), {(V_ONLY, i, n) for i in (31, 33, 50)
                                     for n in (124, 243, 362)})
        self.assertEqual(options(V_ONLY), dict(options("pv-no-q"), pg=16, p_normalization=False))

    def test_rank_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(verified_source(root)["commit"])
            source = snapshot()
            self.assertIn("run.py", source["sha256"])
            source["sha256"]["e5m3"] = "a" * 64
            for i in [0, 1]:
                (root / f"source-{i}.json").write_text(json.dumps(source))
            self.assertEqual(verified_source(root, required=True), source)
            other = dict(source, commit="1" * 40)
            (root / "source-1.json").write_text(json.dumps(other))
            with self.assertRaises(ValueError):
                verified_source(root, required=True)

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
