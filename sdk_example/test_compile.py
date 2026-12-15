"""Integration and data checks for the optional DSPy example."""

import unittest

import dspy

from compile_geography import datasets, metric, run


class CompileTests(unittest.TestCase):
    def test_regions_do_not_cross_splits(self):
        groups = datasets()
        train, val, test = ({row.evidence for row in groups[name]}
                            for name in ("train", "validation", "test"))
        self.assertTrue(train.isdisjoint(val | test))
        self.assertTrue(val.isdisjoint(test))
        self.assertEqual([len(rows) for rows in groups.values()], [6, 3, 3])

    def test_metric_reports_missing_evidence(self):
        case = datasets()["test"][0]
        result = metric(case, dspy.Prediction(population="0"))
        self.assertEqual(result.score, 0)
        self.assertIn(case.evidence, result.feedback)
        self.assertEqual(metric(case, dspy.Prediction(population="61,000")).score, 1)

    def test_sdk_selects_reflected_instruction(self):
        result = run()
        self.assertEqual(result["validation_scores"], [0, 1])
        self.assertEqual(result["selected_candidate"], 1)
        self.assertEqual(result["optimizer_metric_calls"], 24)
        self.assertEqual([r["score"] for r in result["held_out_before"]], [0, 0, 0])
        self.assertEqual([r["score"] for r in result["held_out_after"]], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
