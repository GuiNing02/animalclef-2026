from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pandas as pd

from local_matching import open_feature_cache
from benchmark_graphs import replay_calibrator
from candidate_graph import keys
from benchmark_release_scoring import ClusterEvaluation, fitted_calibrator, model_pairs
from complete_local_matches import candidate_lists, reuse_descriptor_overlay
from release_pipeline import required_encoders


class CandidateTests(unittest.TestCase):
    def test_query_labels_do_not_influence_nested_view_and_gallery_candidates(self):
        images = pd.DataFrame({
            "image_index": range(7), "role": ["query"] * 3 + ["gallery"] * 4,
            "identity": ["q0", "q1", "q2", "id1", "id1", "id2", "id3"],
            "orientation": ["top", "top", "left", "", "", "", ""],
        })
        similarity = np.array([
            [1, .9, .3, .8, .7, .6, .5],
            [.9, 1, .2, .8, .7, .6, .5],
            [.3, .2, 1, .8, .7, .6, .5],
            [.8, .8, .8, 1, 0, 0, 0],
            [.7, .7, .7, 0, 1, 0, 0],
            [.6, .6, .6, 0, 0, 1, 0],
            [.5, .5, .5, 0, 0, 0, 1],
        ])
        make = lambda cohort: candidate_lists(cohort, similarity, [1, 2], 2, 1, 1)
        before = make(images)
        changed = images.copy()
        changed.loc[changed.role.eq("query"), "identity"] = ["id1", "id1", "id2"]
        after = make(changed)
        small = keys(before[1])
        self.assertEqual(small, keys(after[1]))
        self.assertLessEqual(small, keys(before[2]))
        self.assertIn((0, 2), small)
        self.assertIn((0, 3), small)
        self.assertIn((0, 5), small)
        self.assertNotIn((0, 4), small)
        self.assertNotIn((0, 6), small)
        self.assertFalse(any(a >= 3 and b >= 3 for a, b in small))

    def test_outside_pairs_never_receive_candidate_flag(self):
        images = pd.DataFrame({"image_index": [1, 2, 3, 4], "identity": ["a", "a", "b", "c"]})
        candidates = pd.DataFrame({"a": [1], "b": [3]})
        sampled = pd.DataFrame({"a": [1], "b": [2], "pair_sample": ["positive"]})
        fit = model_pairs(images, candidates, sampled, ratio=1, seed=27)
        self.assertEqual(keys(fit[fit.graph_candidate]), {(1, 3)})
        self.assertTrue(fit.loc[(fit.a == 1) & (fit.b == 2), "same_id"].item())


class ScoreTests(unittest.TestCase):
    def test_nonpositive_global_logistic_slope_reverts_to_increasing_calibration(self):
        fit = pd.DataFrame({"cosine": [0.1, 0.2, 0.8, 0.9],
                            "same_id": [True, True, False, False], "pair_sample": ["fit"] * 4})
        model = fitted_calibrator(fit, "dino", "logistic")
        self.assertLess(model["original_logistic_slope"], 0)
        self.assertEqual(model["calibrator"], "isotonic")
        score = replay_calibrator(model, dense=np.linspace(-1., 1., 11))
        self.assertTrue((np.diff(score) >= 0.).all())

    def test_query_gallery_metrics_and_reference_anchoring(self):
        images = pd.DataFrame({"image_index": [2, 3, 4, 5], "role": ["query"] * 3 + ["gallery"],
                               "identity": ["a", "a", "b", "a"], "known": [True, True, False, True],
                               "orientation": ["left", "right", "right", "right"]})
        score = np.array([[1, .95, .05, .9], [.95, 1, .05, .99], [.05, .05, 1, .1], [.9, .99, .1, 1]])
        evaluation = ClusterEvaluation(images)
        results = evaluation.run(score, ["average", "independent_average"], [.5])
        for row in results:
            self.assertEqual(row["metrics"]["mixed_query"]["ari"], 1.)
        details = evaluation.details(score, .5, "LynxID2025")
        self.assertEqual(details["query_gallery"]["positives"], 2)
        self.assertEqual(details["query_query"]["positives"], 1)

    def test_global_only_scoring_does_not_require_candidate_encoder_extraction(self):
        build = {"candidate_plan": "blend_50"}
        model = {"type": "fixed", "globals": {"Mega-L": 1.}, "locals": []}
        self.assertEqual(required_encoders(model, build), {"Mega-L"})
        model["locals"] = [{"method": "aliked"}]
        self.assertEqual(required_encoders(model, build), {"DINOv2", "Mega-T", "Mega-L"})


class CacheTests(unittest.TestCase):
    def test_overlay_copies_only_requested_compatible_cached_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.h5"
            target = Path(folder) / "new.h5"
            with open_feature_cache(source, 4, 2, {"fp32": True}) as handle:
                signature = handle.attrs["signature"]
                handle["done"][[1, 2]] = True
                handle["counts"][1] = 1
                handle["coords"][1, 0] = [4, 5]
                handle["descriptors"][1, 0] = [.3, .4]
            wanted = np.array([1, 3])
            self.assertEqual(reuse_descriptor_overlay(target, wanted, 4, 2, signature, [source]), 1)
            self.assertEqual(reuse_descriptor_overlay(target, wanted, 4, 2, signature, [source]), 1)
            with h5py.File(target, "r") as handle:
                np.testing.assert_array_equal(handle["done"][:], [False, True, False, False])
                np.testing.assert_allclose(handle["descriptors"][1, 0], [.3, .4])
