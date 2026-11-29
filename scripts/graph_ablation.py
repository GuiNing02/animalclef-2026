"""Evaluate graph ablations and diagnose clustering errors."""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

import identity_evaluation


def ranked_neighbors(matrix, image_indices, k, eligible=None):
    """Return directed rows of positive neighbors, with stable image-index tie breaks."""
    images = np.asarray(image_indices)
    n = len(images)
    if (k < 1 or matrix.shape != (n, n) or len(np.unique(images)) != n
            or not np.isfinite(matrix).all()
            or (eligible is not None and eligible.shape != matrix.shape)):
        raise ValueError("Expected a finite square score matrix, unique image indices and positive k")
    # FP32 matrix multiplication can round the two directions differently.
    symmetric = (matrix + matrix.T) * 0.5
    directed = []
    for row, scores in enumerate(symmetric):
        allowed = scores > 0
        allowed[row] = False
        if eligible is not None:
            allowed &= eligible[row]
        candidates = np.flatnonzero(allowed)
        order = np.lexsort((images[candidates], -scores[candidates]))
        directed.append(candidates[order[:k]])
    return directed


def mutual_knn(matrix, image_indices, k, gallery):
    """Zero one-sided edges, leaving the trusted gallery block for identity benchmark anchors."""
    gallery_block = gallery[:, None] & gallery[None, :]
    choices = ranked_neighbors(matrix, image_indices, k, ~gallery_block)
    directed = np.zeros_like(matrix, dtype=bool)
    for row, neighbors in enumerate(choices):
        directed[row, neighbors] = True
    keep = (directed & directed.T) | gallery_block
    np.fill_diagonal(keep, True)
    return np.where(keep, matrix, 0.0)


def safe_divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def query_masks(problem):
    query = problem["query"]
    return {
        "mixed_query": query,
        "known_query": query & problem["known"],
        "unknown_query": query & ~problem["known"],
    }


def sample_metrics(truth, scores, threshold):
    n = len(truth)
    positives = int(truth.sum())
    supported = 0 < positives < n
    chosen = scores >= threshold
    correct = int((chosen & truth).sum())
    return {
        "pairs": n,
        "positives": positives,
        "roc_auc": float(roc_auc_score(truth, scores)) if supported else None,
        "average_precision": float(average_precision_score(truth, scores)) if supported else None,
        "brier": float(brier_score_loss(truth, scores)) if n else None,
        "precision": safe_divide(correct, int(chosen.sum())),
        "recall": safe_divide(correct, positives),
    }


def cluster_pair_metrics(identity, prediction):
    metrics = identity_evaluation.cluster_metrics(identity, prediction)
    counts = pd.Series(identity).value_counts().to_numpy(dtype=np.int64)
    positive = int((counts * (counts - 1) // 2).sum())
    tp = positive - (metrics["false_split_pairs"] or 0)
    metrics["positive_pairs"] = positive
    metrics["pair_precision"] = safe_divide(tp, tp + (metrics["false_merge_pairs"] or 0))
    metrics["pair_recall"] = safe_divide(tp, positive)
    return metrics


def edge_diagnostics(images, problem, matrix, threshold):
    gallery = problem["gallery"]
    upper = np.triu(~(gallery[:, None] & gallery[None, :]), 1)
    truth = problem["identity"]
    positives = upper & (truth[:, None] == truth[None, :])
    graph = identity_evaluation.local_matrix(problem, np.ones(len(problem["a"]), dtype=float)) > 0
    viable = matrix > 0
    active = matrix >= threshold
    orientation = images.orientation.to_numpy()
    left = orientation == "left"
    right = orientation == "right"
    top = orientation == "top"
    side = left | right
    left_right = (left[:, None] & right[None, :]) | (right[:, None] & left[None, :])
    top_side = (top[:, None] & side[None, :]) | (side[:, None] & top[None, :])
    diagnostics = {
        "eligible_positive_weight_edges": int((upper & viable).sum()),
        "active_edges_at_cut": int((upper & active).sum()),
        "isolated_query_at_cut": int((problem["query"] & ~(active & (upper | upper.T)).any(axis=1)).sum()),
    }
    for name, selected in (
        ("all", positives), ("left_right", positives & left_right), ("top_side", positives & top_side),
    ):
        diagnostics[name] = {
            "possible_positive_pairs": int(selected.sum()),
            "local_candidate_positive_pairs": int((selected & graph).sum()),
            "nonzero_positive_pairs": int((selected & viable).sum()),
            "local_candidate_positive_pairs_retained": int((selected & graph & viable).sum()),
            "positive_pairs_at_cut": int((selected & active).sum()),
        }
    return diagnostics


def anchor_diagnostics(clusters, problem, matrix, threshold):
    gallery = problem["gallery"]
    results = {"anchored_queries": 0, "unknown_anchored_queries": 0,
               "anchored_below_direct_cut": 0, "zero_direct_score": 0, "clusters_with_multiple_gallery_ids": 0}
    for label in np.unique(clusters[gallery]):
        groups = clusters == label
        anchors = np.flatnonzero(gallery & groups)
        query = np.flatnonzero(problem["query"] & groups)
        direct = matrix[np.ix_(query, anchors)].max(axis=1)
        results["anchored_queries"] += len(query)
        results["unknown_anchored_queries"] += int((~problem["known"][query]).sum())
        results["anchored_below_direct_cut"] += int((direct < threshold - 1e-12).sum())
        results["zero_direct_score"] += int((direct == 0).sum())
        results["clusters_with_multiple_gallery_ids"] += int(len(set(problem["identity"][anchors])) > 1)
    return results


def evaluate_graph(images, pairs, problem, evidence, case):
    started = perf_counter()
    matrix = evidence.matrix
    if case["k"] is not None:
        matrix = mutual_knn(matrix, problem["indices"], case["k"], problem["gallery"])
    threshold = case["threshold"]
    anchored = identity_evaluation.anchor_references(matrix, problem)
    clusters = identity_evaluation.cluster_predictions(anchored, case["clustering"], threshold)
    predictions = identity_evaluation.anchored_labels(clusters, problem, anchored)

    sampled = pairs.pair_sample.ne("").to_numpy()
    labels = pairs.same_id.to_numpy(dtype=bool)
    a, b = problem["a"], problem["b"]
    effective = matrix[a, b]
    scores = {}
    for name, mask in query_masks(problem).items():
        use = mask[a] & mask[b] & sampled
        scores[name] = {
            "clustering": cluster_pair_metrics(problem["identity"][mask], predictions[mask]),
            "calibrated_pairs": sample_metrics(labels[use], evidence.pair_scores[use], threshold),
            "graph_scores_on_same_pairs": sample_metrics(labels[use], effective[use], threshold),
        }
    result = {
        **case, "scores": scores, "graph": edge_diagnostics(images, problem, matrix, threshold),
        "anchors": anchor_diagnostics(clusters, problem, anchored, threshold),
        "evaluation_seconds": perf_counter() - started, "gpu_peak_allocated_mib": 0,
    }
    return result, predictions


def ari(result, population="mixed_query"):
    return result["scores"][population]["clustering"]["ari"]


def passes_guard(candidate, reference, spec):
    gain = ari(candidate) - ari(reference)
    if gain < spec["minimum_ari_gain"] - 1e-12:
        return False
    for population in ("known_query", "unknown_query"):
        test, baseline = ari(candidate, population), ari(reference, population)
        if test is not None and baseline is not None and test < baseline - spec["maximum_subgroup_ari_loss"]:
            return False
    return True
