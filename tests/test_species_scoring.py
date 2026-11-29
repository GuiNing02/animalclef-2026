import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark_clustering import independent_anchors
from train_lynx_projection import IdentityBatches, Projection, supcon_loss
from benchmark_species_scoring import cross_hard_negatives, wins
from development_protocol import round1_cohort


class SpeciesScoringTests(unittest.TestCase):
    def test_projection_is_unit_norm(self):
        embedding = torch.eye(4)
        with torch.inference_mode():
            projected = Projection(4, 3).eval()(embedding)
        self.assertEqual(projected.shape, (4, 3))
        torch.testing.assert_close(projected.norm(dim=1), torch.ones(4))

    def test_batch_keeps_every_identity_and_both_sides(self):
        images = pd.DataFrame({"identity": np.repeat(list("ABCDE"), 2),
                               "component": np.repeat(np.arange(5), 2),
                               "orientation": ["left", "right"] * 5})
        features = np.tile(np.eye(5)[:, None, :], (1, 2, 1)).reshape(10, 5)
        batches = IdentityBatches(images, features, {"identities_per_batch": 2,
                                 "images_per_identity": 2, "seed": 10, "hard_neighbor_pool": 2})
        epoch = list(batches.epoch())
        self.assertEqual(sorted(np.concatenate([indices for indices, _ in epoch]).tolist()), list(range(10)))
        for _, detail in epoch:
            self.assertGreaterEqual(detail["identities"], 2)
            self.assertEqual(detail["identities"], detail["cross_view_identities"])
            self.assertGreater(detail["mined_negatives"], 0)

    def test_uncertain_negatives_are_masked(self):
        embedding = torch.ones((4, 1))
        identities = torch.tensor([0, 0, 1, 1])
        connected = supcon_loss(embedding, identities, torch.zeros(4), .1)
        separate = supcon_loss(embedding, identities, identities, .1)
        torch.testing.assert_close(connected, torch.tensor(0.))
        self.assertGreater(separate.item(), 0.)
        with self.assertRaisesRegex(ValueError, "distinct positive"):
            supcon_loss(embedding, torch.arange(4), identities, .1)

    def test_cross_view_mining_excludes_duplicates_and_existing_pairs(self):
        images = pd.DataFrame({"image_index": [11, 12, 13, 14, 15],
                               "orientation": ["top", "right", "left", "right", "left"],
                               "identity": ["a", "a", "c", "d", "e"],
                               "component": [1, 1, 1, 2, 3]})
        cosine = np.ones((len(images), len(images)))
        existing = pd.DataFrame({"a": [11], "b": [14]})
        result = cross_hard_negatives(images, cosine, existing, 4)
        self.assertEqual(list(result[["a", "b"]].itertuples(index=False, name=None)), [(11, 15)])
        self.assertFalse(result.same_id.any())

    def test_candidate_guard_controls_false_merges(self):
        def result(ari, merges, splits):
            return {"clustering": {"scores": {"mixed_query": {"clustering": {
                "ari": ari, "false_merge_pairs": merges, "false_split_pairs": splits,
            }}}}}

        guard = {"minimum_calib_ari_gain": .005, "maximum_added_false_merges": 2}
        baseline = result(.2, 0, 20)
        self.assertTrue(wins(result(.206, 2, 19), baseline, guard))
        self.assertFalse(wins(result(.206, 3, 19), baseline, guard))
        self.assertFalse(wins(result(.204, 0, 12), baseline, guard))
        self.assertFalse(wins(result(.21, 0, 20), baseline, guard))

    def test_development_loader_rejects_confirm_before_io(self):
        with self.assertRaisesRegex(ValueError, "only accepts Fit and Calib"):
            round1_cohort(Path("unused"), None, "LynxID2025", "confirm")

    def test_conflicting_references_cannot_anchor_a_query_cluster(self):
        scores = np.eye(5)
        for a, b, score in ((0, 2, .9), (1, 3, .8), (2, 3, .85), (1, 4, .9)):
            scores[a, b] = scores[b, a] = score
        gallery = np.array([True, True, False, False, False])
        labels, stats = independent_anchors(scores, gallery, np.array(["a", "b"]), "average", .7)
        self.assertEqual(labels[0], labels[1])
        self.assertTrue(labels[0].startswith("group_"))
        self.assertEqual(labels[2], "reference_b")
        self.assertEqual(stats["ambiguous_query_clusters_kept_unanchored"], 1)
        self.assertEqual(stats["anchored_queries"], 1)
