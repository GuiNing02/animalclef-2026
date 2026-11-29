import unittest

import numpy as np

import identity_evaluation
from benchmark_graphs import replay_calibrator
from retrieval_diagnostics import size_profile
from graph_ablation import cluster_pair_metrics, mutual_knn, ranked_neighbors, sample_metrics


class MutualKnnTests(unittest.TestCase):
    def test_prunes_one_sided_edges_and_preserves_original_values(self):
        scores = np.array([[1., .9, .5], [.9, 1., .8], [.5, .8, 1.]])
        expected = np.array([[1., .9, 0.], [.9, 1., 0.], [0., 0., 1.]])
        snapshot = scores.copy()
        masked = mutual_knn(scores, [20, 30, 40], 1, np.zeros(3, dtype=bool))
        np.testing.assert_array_equal(masked, expected)
        np.testing.assert_array_equal(scores, snapshot)

    def test_tie_break_is_independent_of_dataframe_row_order(self):
        scores = np.array([[1., .8, .8], [.8, 1., .8], [.8, .8, 1.]])
        ids = np.array([60, 20, 50])
        reorder = [2, 0, 1]
        gallery = np.zeros(3, dtype=bool)
        masked = mutual_knn(scores, ids, 1, gallery)
        self.assertEqual(masked[1, 2], .8)
        self.assertEqual(masked[0, 1], 0.)
        np.testing.assert_array_equal(
            mutual_knn(scores[np.ix_(reorder, reorder)], ids[reorder], 1, gallery),
            masked[np.ix_(reorder, reorder)],
        )

    def test_gallery_constraints_do_not_use_neighbor_capacity(self):
        scores = np.array([[1., .98, .76], [.98, 1., .7], [.76, .7, 1.]])
        gallery = np.array([True, True, False])
        masked = mutual_knn(scores, [10, 20, 30], 1, gallery)
        self.assertEqual(masked[0, 1], .98)
        self.assertEqual(masked[0, 2], .76)
        problem = {"gallery": gallery, "identity": np.array(["a", "b", "hidden"])}
        anchored = identity_evaluation.anchor_references(masked, problem)
        self.assertEqual(anchored[0, 1], 0.)
        self.assertEqual(anchored[0, 2], .76)

    def test_ranking_ignores_zero_and_rejects_nonfinite_scores(self):
        rows = ranked_neighbors(np.eye(4), [0, 1, 2, 3], 25)
        self.assertTrue(all(len(row) == 0 for row in rows))
        with self.assertRaises(ValueError):
            ranked_neighbors(np.array([[1., float("nan")], [0., 1.]]), [0, 1], 1)


class MetricsTests(unittest.TestCase):
    def test_missing_comparisons_are_explicit(self):
        empty = sample_metrics(np.array([], dtype=bool), np.array([]), .5)
        self.assertEqual(empty["pairs"], 0)
        self.assertIsNone(empty["brier"])
        self.assertIsNone(empty["precision"])
        all_positive = sample_metrics(np.array([True]), np.array([.8]), .5)
        self.assertIsNone(all_positive["roc_auc"])
        self.assertAlmostEqual(all_positive["brier"], .04)

    def test_query_pair_errors_and_profiles(self):
        score = cluster_pair_metrics(["a", "a", "b", "b"], ["x", "x", "x", "y"])
        self.assertEqual(score["false_merge_pairs"], 2)
        self.assertEqual(score["false_split_pairs"], 1)
        self.assertAlmostEqual(score["pair_precision"], 1 / 3)
        self.assertEqual(score["pair_recall"], .5)
        self.assertEqual(size_profile([1, 1, 2, 3])["size_histogram"], {"1": 2, "2": 1})

    def test_restore_calibration_without_labels(self):
        logistic = {"calibrator": "logistic", "parameters": {"parameters":
                    {"center": [0.], "scale": [1.], "coef": [1.], "intercept": 0.}}}
        isotonic = {"calibrator": "isotonic", "parameters": {"parameters":
                    {"x": [-1., 1.], "y": [.2, .6]}}}
        np.testing.assert_allclose(replay_calibrator(logistic, dense=np.array([0.])), [.5])
        np.testing.assert_allclose(replay_calibrator(isotonic, dense=np.array([-2., 0., 2.])), [.2, .4, .6])


if __name__ == "__main__":
    unittest.main()
