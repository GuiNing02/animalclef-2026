import unittest

import numpy as np
import pandas as pd

from candidate_graph import SALAMANDER, TURTLE, accepts, candidate_keys, extension
from infer_baseline import gallery_nodes
from lynx_view_analysis import rank_by_score, view_groups


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.images = pd.DataFrame({
            "image_index": [0, 1, 2, 3, 4],
            "orientation": ["top", "top", "left", "right", ""],
            "role": ["gallery", "gallery", "query", "query", "query"],
        })
        raw = np.array([[1., 0], [.9, .4], [.7, .8], [.6, .8], [0., 1.]])
        self.unit = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def test_cross_search_uses_view_and_excludes_known_gallery_pairs(self):
        edges = candidate_keys(self.images, self.unit, cross=10)
        self.assertIn((0, 2), edges)
        self.assertIn((2, 3), edges)
        self.assertNotIn((0, 1), edges)
        self.assertFalse(any(4 in edge for edge in edges))
        self.assertTrue(all(a < b for a, b in edges))

    def test_extensions_leave_existing_graph_and_pair_frame_unchanged(self):
        input_pairs = pd.DataFrame({"a": [0, 0], "b": [2, 3], "graph_candidate": [True, False]})
        before = input_pairs.copy()
        config = {"cross_view_top_k": [2, 5], "turtle_top_k": [5, 10]}
        for species in (SALAMANDER, TURTLE):
            added = extension(self.images, input_pairs, self.unit, species, config)
            keys = set(added.itertuples(index=False, name=None))
            self.assertNotIn((0, 2), keys)
            self.assertIn((0, 3), keys)
        pd.testing.assert_frame_equal(input_pairs, before)

    def test_guard_rejects_extra_merges_despite_ari_gain(self):
        def result(value, merges, splits):
            return {"scores": {group: {"clustering": {
                "ari": value, "false_merge_pairs": merges, "false_split_pairs": splits,
            }} for group in ("mixed_query", "known_query", "unknown_query")}}
        config = {"min_mixed_ari_gain": .005, "max_subgroup_ari_loss": .02, "max_extra_false_merges": 2}
        accepted, gates = accepts(result(.2, 4, 20), result(.23, 7, 14), config, recall=True)
        self.assertFalse(accepted)
        self.assertTrue(gates["mixed_ari"] and gates["fewer_false_splits"])


class ReferenceAndViewTests(unittest.TestCase):
    def test_gallery_ignores_official_queries_and_prefers_cached_distinct_pose(self):
        images = pd.DataFrame({
            "image_index": list(range(5)), "identity": ["a", "a", "a", "a", ""],
            "orientation": ["left", "left", "right", "right", "right"], "date": [""] * 5,
            "split": ["train"] * 4 + ["test"], "sha256": ["a", "a", "b", "c", "d"],
        })
        seen = np.array([True, True, True, False, True])
        self.assertEqual(gallery_nodes(images, seen, 2), {0, 2})

    def test_view_adjustment_changes_only_cross_candidate_scores(self):
        self.assertEqual(view_groups(pd.Series(["left", "left", "top"]),
                                     pd.Series(["right", "left", "right"])).tolist(),
                         ["cross", "same", "other"])
        sample = pd.DataFrame({"query": [1, 1], "rank": [1, 2], "cosine": [.4, .6],
                               "local_probability": [.7, .5],
                               "view": ["same_left_or_right", "cross_left_right"]})
        label = {"source_center": .5, "target_center": .6, "scale": 1.2}
        before = rank_by_score(sample, .5, None).set_index("rank")
        after = rank_by_score(sample, .5, {"global_score": label, "local_score": label}).set_index("rank")
        self.assertEqual(after.loc[1, "score"], before.loc[1, "score"])
        self.assertNotEqual(after.loc[2, "score"], before.loc[2, "score"])


if __name__ == "__main__":
    unittest.main()
