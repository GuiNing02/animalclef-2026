import unittest

import numpy as np
import pandas as pd

from benchmark_embeddings import retrieval
from benchmark_pair_scoring import LOCAL, feature_rows
from identity_splits import identity_components, sample_groups


class PairScoringTests(unittest.TestCase):
    def test_near_duplicate_links_keep_identity_components_together(self):
        rows = pd.DataFrame({"identity": ["x", "y", "z", "w"], "sha256": ["a", "b", "b", "c"]})
        dups = pd.DataFrame({"identity_a": ["x"], "identity_b": ["y"]})
        self.assertEqual(identity_components(rows, dups).tolist(), ["x", "x", "x", "w"])

    def test_partition_size_sampling_is_deterministic(self):
        groups = pd.DataFrame({"images": [1, 2, 6, 7, 21, 22, 100]}, index=list("abcdefg"))
        one = sample_groups(groups, 5, np.random.default_rng(61))
        two = sample_groups(groups, 5, np.random.default_rng(61))
        self.assertEqual(one, two)
        self.assertEqual(len(one), 5)

    def test_missing_and_observed_zero_are_separate(self):
        edges = pd.DataFrame({"a": [0, 0, 1], "b": [1, 2, 2], "graph_candidate": [True, True, False]})
        images = pd.DataFrame({"image_index": [0, 1, 2], "orientation": ["left", "right", ""]})
        stats = pd.DataFrame({**{name: [0., 6.] for name in LOCAL}, "a": [0, 1], "b": [1, 2]})
        features, counts, _ = feature_rows(edges, images, {"DINOv2": np.eye(3)},
                                           [({"method": "aliked"}, .5, stats, None)], only_graph=True)
        self.assertEqual(features.aliked_available.tolist(), [1., 0., 0.])
        self.assertEqual(features.aliked_matches[0], 0.)
        self.assertTrue(np.isnan(features.aliked_matches[1]))
        self.assertTrue(np.isnan(features.aliked_matches[2]))
        self.assertEqual(counts["aliked"]["computed_no_matches"], 1)
        self.assertEqual(features.cross_view.tolist(), [1., 0., 0.])

    def test_cross_view_retrieval_reports_eligible_query_population(self):
        frame = pd.DataFrame({"role": ["query", "query", "gallery", "gallery"],
                              "known": [True, True, True, True],
                              "orientation": ["left", "left", "right", "left"],
                              "identity": ["A", "B", "A", "B"]})
        matrix = np.eye(4)
        matrix[0, 3] = .95
        matrix[0, 2] = .8
        matrix[1, 3] = 1.
        ranks = retrieval(matrix, frame, "LynxID2025", 50)
        self.assertEqual(ranks["known"]["top1"], .5)
        self.assertEqual(ranks["cross_view"]["queries"], 1)
        self.assertEqual(ranks["cross_view"]["top1"], 1.)


if __name__ == "__main__":
    unittest.main()
