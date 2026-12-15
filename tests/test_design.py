"""Offline checks for sampling and partial response."""
from importlib.util import module_from_spec, spec_from_file_location
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / "src/toxicity/design.py"
spec = spec_from_file_location("design", path)
design = module_from_spec(spec)
spec.loader.exec_module(design)


class DesignTest(unittest.TestCase):
    def setUp(self):
        self.key = [dict(sample_id=str(i), comment_id=f"c{i}", channel="a",
                         stratum="f" if i < 2 else "u", weight=2 if i < 2 else 4)
                    for i in range(4)]
        self.labels = [dict(sample_id="0", toxic="yes"), dict(sample_id="3", toxic="0")]

    def test_remainder_and_capacity(self):
        plans = design.allocate({"a": (1, 1), "b": (1000, 1000), "c": (1000, 0)}, 399, 0.5)
        self.assertEqual(plans["a"], (1, 1))
        self.assertEqual(sum(sum(x) for x in plans.values()), 399)
        self.assertEqual(plans["c"][1], 0)
        plans = design.allocate(dict.fromkeys("abc", (100, 100)), 400, 0.5)
        self.assertEqual(sorted(map(sum, plans.values())), [133, 133, 134])

    def test_stratum_coverage_for_all_sizes(self):
        capacities = {"a": (0, 1), "b": (1, 5), "c": (5, 1)}
        for size in range(5, 14):
            for share in [0, 0.5, 1]:
                plan = design.allocate(capacities, size, share)
                self.assertEqual(sum(map(sum, plan.values())), size)
                for c in plan:
                    for n, available in zip(plan[c], capacities[c]):
                        self.assertTrue(int(available > 0) <= n <= available)

    def test_impossible_frames(self):
        for n in [0, 1, 4]:
            with self.assertRaises(ValueError):
                design.allocate({"a": (1, 2)}, n, 0.5)

    def test_partial_response(self):
        stats, weights = design.audit(self.key, self.labels)
        self.assertEqual(weights, {"0": 4, "3": 8})
        self.assertAlmostEqual(stats["completion_low"], 2 / 12)
        self.assertAlmostEqual(stats["completion_high"], 8 / 12)
        stats, weights = design.audit(self.key, self.labels[:1])
        self.assertIsNone(weights)
        self.assertEqual(stats["unanswered_strata"], 1)

    def test_complete_response(self):
        labels = self.labels + [dict(sample_id="1", toxic="0"), dict(sample_id="2", toxic="1")]
        stats, weights = design.audit(self.key, labels)
        self.assertEqual(sum(weights.values()), 12)
        self.assertEqual(stats["completion_low"], stats["completion_high"])

    def test_join_errors(self):
        for row in [{"sample_id": "4", "toxic": "1"}, self.labels[0],
                    {"sample_id": "1", "toxic": "unknown"}]:
            with self.assertRaises(ValueError):
                design.audit(self.key, self.labels + [row])
        for field, value in [("weight", math.nan), ("weight", 1), ("sample_id", "1"),
                             ("comment_id", "c2"), ("channel", "b")]:
            key = [dict(self.key[0], **{field: value})] + self.key[1:]
            with self.assertRaises(ValueError):
                design.audit(key, self.labels)


if __name__ == "__main__":
    unittest.main()
