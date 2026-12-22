import math
import unittest

import numpy as np

from metrics import (
    coverage,
    distribution_entropy,
    generational_distance,
    hypervolume_2d,
    inverted_generational_distance,
    joint_success_rate,
    maximum_mean_discrepancy,
    nondominated_mask,
    nondominated_sort,
    sinkhorn_cost,
    unique_rows,
    wasserstein,
)

SUPPORT = np.array([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]])
REFERENCE = (1.2, 1.2)
THRESHOLD = (0.6, 0.6)
DISTRIBUTIONS = {
    "Q1": np.array([0.10, 0.80, 0.10]),
    "Q2": np.array([0.20, 0.60, 0.20]),
    "Q3": np.array([1 / 3, 1 / 3, 1 / 3]),
    "Q4": np.array([0.40, 0.20, 0.40]),
    "Q5": np.array([0.45, 0.10, 0.45]),
}


class MetricChecks(unittest.TestCase):
    def test_analytic_counterexample(self):
        self.assertAlmostEqual(hypervolume_2d(SUPPORT, REFERENCE), 0.69, places=12)
        self.assertAlmostEqual(generational_distance(SUPPORT, SUPPORT), 0.0, places=12)
        self.assertAlmostEqual(inverted_generational_distance(SUPPORT, SUPPORT), 0.0, places=12)
        expected_success = {"Q1": 0.80, "Q2": 0.60, "Q3": 1 / 3, "Q4": 0.20, "Q5": 0.10}
        for name, mass in DISTRIBUTIONS.items():
            samples = np.repeat(SUPPORT, 20, axis=0)
            weights = np.repeat(mass / 20, 20)
            self.assertAlmostEqual(hypervolume_2d(samples, REFERENCE), 0.69, places=12)
            self.assertAlmostEqual(generational_distance(samples, SUPPORT), 0.0, places=12)
            self.assertAlmostEqual(joint_success_rate(samples, THRESHOLD, weights), expected_success[name], places=12)
        distance = wasserstein(SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"], order=2)
        self.assertAlmostEqual(distance, math.sqrt(0.35), places=8)
        self.assertAlmostEqual(
            wasserstein(SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"], order=1),
            0.7 * math.sqrt(0.5),
            places=8,
        )

    def test_deduplication_changes_distribution_metrics_only(self):
        samples = np.repeat(SUPPORT, [2, 16, 2], axis=0)
        self.assertAlmostEqual(hypervolume_2d(samples, REFERENCE), 0.69, places=12)
        deduped, mass = unique_rows(samples)
        self.assertEqual(len(deduped), 3)
        self.assertAlmostEqual(joint_success_rate(samples, THRESHOLD), 0.80, places=12)
        self.assertAlmostEqual(joint_success_rate(deduped, THRESHOLD, mass), 0.80, places=12)
        uniform = np.full(3, 1 / 3)
        self.assertAlmostEqual(joint_success_rate(deduped, THRESHOLD, uniform), 1 / 3, places=12)
        self.assertGreater(wasserstein(SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"]), 0.5)
        self.assertAlmostEqual(wasserstein(deduped, uniform, deduped, uniform), 0.0, places=12)

    def test_sinkhorn_is_biased(self):
        exact = 0.35
        entropic = sinkhorn_cost(SUPPORT, DISTRIBUTIONS["Q1"], SUPPORT, DISTRIBUTIONS["Q5"], epsilon=0.5)
        self.assertGreater(abs(entropic - exact), 1e-4)

    def test_edges_and_direction(self):
        with self.assertRaises(ValueError):
            hypervolume_2d(np.zeros((0, 2)), REFERENCE)
        with self.assertRaises(ValueError):
            joint_success_rate(SUPPORT, THRESHOLD, np.array([-1.0, 1.0, 1.0]))
        points = np.array([[1.0, 0.0], [0.0, 1.0]])
        mask = nondominated_mask(points, minimize=False)
        self.assertTrue(mask.all())
        ranks = nondominated_sort(np.vstack((SUPPORT, [[2.0, 2.0]])))
        self.assertEqual(int(ranks[-1]), 1)
        self.assertEqual(coverage(SUPPORT, SUPPORT, epsilon=0.0), 1.0)
        self.assertAlmostEqual(distribution_entropy([1.0, 0.0]), 0.0, places=12)
        self.assertAlmostEqual(maximum_mean_discrepancy(SUPPORT, [1, 0, 0], SUPPORT, [1, 0, 0]), 0.0, places=8)
        self.assertAlmostEqual(wasserstein(SUPPORT, [1, 0, 0], SUPPORT, [0, 0, 1], order=1), math.sqrt(2), places=8)


if __name__ == "__main__":
    unittest.main()
