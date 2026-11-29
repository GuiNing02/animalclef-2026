"""Cached Top-50 retrieval and unlabeled Texas Horned Lizard diagnostics."""

import logging
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

import identity_evaluation
from global_embeddings import load_json, sha256_file, store_json
from graph_ablation import ranked_neighbors


LOGGER = logging.getLogger(__name__)
LYNX = "LynxID2025"
TEXAS = "TexasHornedLizards"
PAIR_KEYS = ["a", "b"]


def known_gallery_ranking(cache, part):
    images, _ = cache.split(LYNX, part)
    lookup = images.set_index("image_index")
    rank = cache.rankings(LYNX, part)
    rank = rank.loc[rank["query"].isin(images.loc[images.known, "image_index"])].copy()
    if rank.duplicated(["query", "gallery"]).any():
        raise ValueError("Duplicate Lynx gallery candidate")
    rank["a"] = rank[["query", "gallery"]].min(axis=1)
    rank["b"] = rank[["query", "gallery"]].max(axis=1)
    rank["correct"] = rank["query"].map(lookup.identity).eq(rank.gallery.map(lookup.identity))
    query_view = rank["query"].map(lookup.orientation)
    gallery_view = rank.gallery.map(lookup.orientation)
    comparable = query_view.isin(("left", "right")) & gallery_view.isin(("left", "right"))
    rank["view"] = np.where(comparable, np.where(query_view.eq(gallery_view), "same_left_or_right",
                                                  "cross_left_right"), "other")
    return rank


def retrieval_metrics(ranking, weight):
    ranking = ranking.copy()
    ranking["score"] = (1 - weight) * ((ranking.cosine + 1) / 2)
    if weight:
        if ranking.local_probability.isna().any():
            raise ValueError("A reranked query is missing local evidence")
        ranking["score"] += weight * ranking.local_probability
    ranking.sort_values(["query", "score", "rank"], ascending=[True, False, True], inplace=True)
    scores = {}
    for name, frame in (
        ("all_known", ranking),
        ("same_left_or_right", ranking[ranking.view.eq("same_left_or_right")]),
        ("cross_left_right", ranking[ranking.view.eq("cross_left_right")]),
    ):
        # View metrics rank only candidates in the given view group.
        n = frame["query"].nunique()
        rank = frame.groupby("query").cumcount() + 1
        scores[name] = {"queries": n, "pairs": len(frame),
                        "positive_pairs": int(frame.correct.sum()),
                        "queries_with_positive_candidate": int(frame[frame.correct]["query"].nunique())}
        for k in (1, 5):
            hits = frame[(rank <= k) & frame.correct]["query"].nunique()
            scores[name][f"top{k}"] = hits / n if n else None
    return scores


def supplemental_lynx_matches(cache, target, checkpoint_root, method, cap, remaining):
    from local_matching import match_pairs

    descriptor = Path("local_features", cache.scope, LYNX, "raw", f"{method}.h5")
    descriptor_path = cache.track(descriptor)
    manifest = load_json(cache.track(descriptor.with_suffix(".json")))
    checkpoints = load_json(checkpoint_root / "weights.json")
    if (not manifest["fp32"] or manifest["max_points"] < cap
            or manifest["code"] != checkpoints["source_commit"]
            or manifest["weights"] != checkpoints["methods"][method]):
        raise ValueError(f"Incompatible descriptor source for Lynx {method}")
    directory = target / "lynx_calib_matches" / method
    directory.mkdir(parents=True, exist_ok=True)
    remaining.to_csv(directory / "pair_plan.csv", index=False)
    LOGGER.info("Lynx Calib %s: matching %d missing pairs from cached descriptors", method, len(remaining))
    # Both methods use cached cap-1024 descriptors. No GPU validation corner cases are involved.
    if cap != 1024:
        raise ValueError("Supplemental Lynx matching currently supports a cap of 1024")
    shard = match_pairs(cache.options, cache.rows, remaining, method, LYNX, "raw", 0, 1, [cap],
                        descriptor_cache=descriptor_path, output_directory=directory,
                        checkpoint_root=checkpoint_root)
    info = load_json(shard.with_suffix(".json"))
    info["shard"] = str(shard.relative_to(target))
    info["sha256"] = sha256_file(shard)
    return pd.read_csv(shard), info


def lynx_calib(cache, target, checkpoints, replay_calibrator):
    _, choices = cache.baseline_choices(LYNX)
    rank = known_gallery_ranking(cache, "calib")
    required = rank[PAIR_KEYS].drop_duplicates().sort_values(PAIR_KEYS)
    result = {"dino_all": retrieval_metrics(rank, 0), "methods": {}, "frozen": {},
              "gpu_peak_allocated_mib": 0}
    for method in ("aliked", "disk"):
        choice = choices[method]
        cap = choice["keypoint_cap"]
        raw = cache.matches(LYNX, choice["variant"], method)
        existing = raw[raw.cap.eq(cap)]
        missing = required.merge(existing[PAIR_KEYS], how="left", indicator=True)
        missing = missing.loc[missing._merge.eq("left_only"), PAIR_KEYS]
        supplemental = None
        if len(missing) and checkpoints is not None:
            extra, supplemental = supplemental_lynx_matches(cache, target, checkpoints, method, cap, missing)
            if set(extra[PAIR_KEYS].itertuples(index=False, name=None)) != set(missing.itertuples(index=False, name=None)):
                raise ValueError(f"Supplemental match shard has unexpected keys for {method}")
            existing = pd.concat([existing, extra], ignore_index=True)
            result["gpu_peak_allocated_mib"] = max(result["gpu_peak_allocated_mib"],
                                                  supplemental["peak_allocated_mib"])
        covered = rank.merge(existing, on=PAIR_KEYS, how="left", validate="one_to_one")
        present = covered.matches.notna()
        complete = present.groupby(covered["query"]).transform("all")
        covered.loc[present, "local_probability"] = replay_calibrator(choice, covered[present]) if present.any() else []
        trials = [{"weight": weight, "scores": retrieval_metrics(covered[complete], weight)}
                  for weight in cache.options["lynx_rerank_local_weights"]]
        metric = lambda trial: (
            trial["scores"]["all_known"]["top1"] or 0, trial["scores"]["all_known"]["top5"] or 0,
        )
        best = max(trials, key=metric)
        selected_weight = best["weight"] if complete.all() and not covered.empty else 0.0
        result["methods"][method] = {"cached_pairs": len(required) - len(missing),
                                     "required_pairs": len(required), "matched_pairs": int(present.sum()),
                                     "complete_queries": int(covered.loc[complete, "query"].nunique()),
                                     "trials": trials, "supplemental": supplemental}
        result["frozen"][method] = selected_weight
        LOGGER.info("Lynx Calib %s Top-50 pairs=%d/%d chosen local weight=%.2f",
                    method, present.sum(), len(rank), selected_weight)
    return result


def lynx_holdout(cache, weights, replay_calibrator):
    _, choices = cache.baseline_choices(LYNX)
    rank = known_gallery_ranking(cache, "holdout")
    result = {"dino": retrieval_metrics(rank, 0), "methods": {}}
    for method, weight in weights.items():
        choice = choices[method]
        if weight:
            original = cache.matches(LYNX, "raw", method)
            added = cache.matches(LYNX, "rerank", method)
            matches = pd.concat([original, added], ignore_index=True)
            matches = matches[matches.cap.eq(choice["keypoint_cap"])]
            ranked = rank.merge(matches, on=PAIR_KEYS, how="left", validate="one_to_one")
            if ranked.matches.isna().any():
                raise ValueError(f"Missing historical full Holdout rerank stats for {method}")
            ranked["local_probability"] = replay_calibrator(choice, ranked)
        else:
            ranked = rank
        result["methods"][method] = {"weight": weight, "scores": retrieval_metrics(ranked, weight)}
    return result


def size_profile(labels):
    sizes = np.unique(labels, return_counts=True)[1]
    distribution = pd.Series(sizes).value_counts().sort_index()
    return {"clusters": len(sizes), "singletons": int((sizes == 1).sum()), "max_size": int(sizes.max()),
            "size_histogram": {str(size): int(count) for size, count in distribution.items()}}


def overlap(a, b):
    return float(np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) if len(x) or len(y) else 1.
                          for x, y in zip(a, b)]))


def texas(cache, target):
    started = perf_counter()
    config = cache.options["texas"]
    images = cache.audit[cache.audit.dataset.eq(TEXAS)]
    if images.empty or not images.identity.eq("").all():
        raise ValueError("The Texas unsupervised benchmark expects the official unlabeled cohort")
    indices = images.index.to_numpy()
    ids = images.image_id.to_numpy()
    lookup = pd.Series(np.arange(len(images)), index=indices)
    unit = cache.unit[indices]
    raw_cosine = np.clip(unit @ unit.T, -1, 1)
    expected = len(indices) * (len(indices) - 1) // 2
    definitions = {}
    neighbors, memberships = [], []
    graphs, clusterings = {}, {}
    score_fields = ["matches", "mean_confidence", "median_confidence", "match_ratio",
                    "affine_inliers", "homography_inliers", "affine_inlier_ratio", "homography_inlier_ratio",
                    "affine_error", "homography_error"]

    def evaluate(name, matrix, cuts, stats=None):
        k = config["top_k"]
        graph = ranked_neighbors(matrix, indices, k)
        graphs[name] = graph
        directed = {(a, int(b)) for a, ns in enumerate(graph) for b in ns}
        reciprocity = sum((b, a) in directed for a, b in directed)
        pair_rows = []
        for a, ns in enumerate(graph):
            pair_rows.extend({"case": name, "query_image_id": ids[a], "neighbor_image_id": ids[b],
                              "a": min(indices[a], indices[b]), "b": max(indices[a], indices[b]),
                              "rank": rank, "score": float(matrix[a, b]), "mutual": (int(b), a) in directed}
                             for rank, b in enumerate(ns, 1))
        ranked = pd.DataFrame(pair_rows)
        if stats is not None:
            ranked = ranked.merge(stats[PAIR_KEYS + score_fields], on=PAIR_KEYS, how="left", validate="many_to_one")
        neighbors.append(ranked)
        profiles = {}
        labels_by_case = {}
        for strategy in identity_evaluation.STRATEGIES:
            profiles[strategy] = {}
            for cut in cuts:
                labels = identity_evaluation.cluster_predictions(matrix, strategy, cut)
                labels_by_case[strategy, cut] = labels
                profiles[strategy][str(cut)] = size_profile(labels)
                memberships.append(pd.DataFrame({"case": name, "strategy": strategy, "threshold": cut,
                                                 "image_id": ids, "cluster": labels}))
        clusterings[name] = labels_by_case
        definitions[name] = {
            "neighbor_rows": len(ranked), "top_k_reciprocity": reciprocity / len(directed) if directed else None,
            "median_neighbor_score": float(ranked.score.median()) if len(ranked) else None,
            "median_neighbor_match_confidence": float(ranked.median_confidence.median())
            if stats is not None and len(ranked) else None,
            "median_neighbor_affine_inliers": float(ranked.affine_inliers.median())
            if stats is not None and len(ranked) else None,
            "cluster_profiles": profiles,
        }

    evaluate("dinov2/raw", (raw_cosine + 1) / 2, [config["dino_threshold"]])
    for variant in ("raw", "lizard_ventral"):
        table = cache.matches(TEXAS, variant, "aliked")
        for cap, stats in table.groupby("cap"):
            if len(stats) != expected or not set(stats.a).union(stats.b) <= set(indices):
                raise ValueError(f"Incomplete Texas pair grid for {variant}/{cap}")
            a, b = stats.a.map(lookup).to_numpy(), stats.b.map(lookup).to_numpy()
            for geometry in identity_evaluation.GEOMETRIES:
                support = stats.matches if geometry == "none" else stats[f"{geometry}_inliers"]
                score = stats.median_confidence * np.clip(support / config["support_count"], 0, 1)
                matrix = np.eye(len(indices))
                matrix[a, b] = matrix[b, a] = score
                evaluate(f"aliked/{variant}/{cap}/{geometry}", matrix, config["thresholds"], stats)
    root = target / "texas"
    root.mkdir(parents=True, exist_ok=True)
    pd.concat(neighbors, ignore_index=True).to_csv(root / "neighbors.csv.gz", index=False)
    pd.concat(memberships, ignore_index=True).to_csv(root / "cluster_memberships.csv.gz", index=False)
    stability = {}
    for cap in (512, 1024):
        for geometry in identity_evaluation.GEOMETRIES:
            a = f"aliked/raw/{cap}/{geometry}"
            b = f"aliked/lizard_ventral/{cap}/{geometry}"
            stability[f"{cap}/{geometry}"] = {
                "raw_ventral_topk_jaccard": overlap(graphs[a], graphs[b]),
                "raw_topk_jaccard_vs_dino": overlap(graphs[a], graphs["dinov2/raw"]),
                "ventral_topk_jaccard_vs_dino": overlap(graphs[b], graphs["dinov2/raw"]),
            }
            for case in (a, b):
                # Compare the sets of image pairs assigned to a shared cluster.
                labels = clusterings[case]
                pairs = {}
                for strategy in identity_evaluation.STRATEGIES:
                    for low, high in combinations(config["thresholds"], 2):
                        lo = labels[strategy, low]
                        hi = labels[strategy, high]
                        pos_l = np.triu(lo[:, None] == lo[None, :], 1)
                        pos_h = np.triu(hi[:, None] == hi[None, :], 1)
                        union = (pos_l | pos_h).sum()
                        pairs[f"{strategy}/{low}/{high}"] = (float((pos_l & pos_h).sum() / union)
                                                             if union else None)
                definitions[case]["threshold_coassignment_jaccard"] = pairs
    store_json(root / "summary.json", {
        "images": len(indices), "labeled_images": 0, "pairs_per_crop_cap": expected, "top_k": config["top_k"],
        "supervised_metrics": None, "graph_stability": stability, "cases": definitions,
        "reference_config": {"case": "aliked/raw/1024/affine", "clustering": "average", "threshold": 0.55,
                             "status": "Predeclared diagnostic entry point; all variants are exported"},
        "wall_seconds": perf_counter() - started, "gpu_peak_allocated_mib": 0, "input_sha256": cache.digests,
    })
    LOGGER.info("Texas completed %d unlabeled pictures and %d unique pairs per crop/cap", len(images), expected)
