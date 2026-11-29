"""Fit a simple view-conditioned score adjustment and audit cross-side retrieval."""

from pathlib import Path

import numpy as np
import pandas as pd

import identity_evaluation
from global_embeddings import load_json, sha256_file
from benchmark_graphs import replay_calibrator
from retrieval_diagnostics import known_gallery_ranking, retrieval_metrics
from candidate_graph import KEYS, LYNX


def view_groups(left, right):
    side = left.isin(("left", "right")) & right.isin(("left", "right"))
    return np.where(side, np.where(left.eq(right), "same", "cross"), "other")


def fit_view_adjustment(fit, choice, config):
    fit = fit[(fit.pair_sample.ne("")) & ~fit.same_id].copy()
    fit["view"] = view_groups(fit.orientation_a, fit.orientation_b)
    fit["global_score"] = identity_evaluation.cosine_probability(fit)
    fit["local_score"] = replay_calibrator(choice, fit)
    stats = {}
    for view in ("same", "cross"):
        group = fit[fit.view.eq(view)]
        if len(group) < config["min_fit_negatives_per_group"]:
            return None, {"unavailable": f"{view} negative support {len(group)}"}
        stats[view] = {"n": len(group)}
        for name in ("global_score", "local_score"):
            lo, center, hi = np.quantile(group[name], [.25, .5, .75])
            stats[view][name] = {"median": float(center), "iqr": float(hi - lo)}
    rules = {}
    limit = config["max_scale_ratio"]
    for name in ("global_score", "local_score"):
        same, cross = stats["same"][name], stats["cross"][name]
        floor = config["iqr_floor"]
        ratio = np.clip(max(same["iqr"], floor) / max(cross["iqr"], floor), 1 / limit, limit)
        rules[name] = {"source_center": cross["median"], "target_center": same["median"], "scale": float(ratio)}
    return rules, stats


def rank_by_score(table, weight, adjustment):
    ranked = table.copy()
    global_score = ((ranked.cosine.to_numpy() + 1) / 2).copy()
    local_score = ranked.local_probability.to_numpy().copy()
    cross = ranked.view.eq("cross_left_right").to_numpy()
    if adjustment:
        for name, values in (("global_score", global_score), ("local_score", local_score)):
            rule = adjustment[name]
            values[cross] = rule["target_center"] + (values[cross] - rule["source_center"]) * rule["scale"]
    ranked["score"] = (1 - weight) * global_score + weight * local_score
    return ranked.sort_values(["query", "score", "rank"], ascending=[True, False, True])


def summarize_ranked(ranked):
    # The graph ablation metric helper sorts the column it is given and retains its reporting cohorts.
    return retrieval_metrics(ranked.assign(cosine=2 * ranked.score - 1), 0)


def diagnose(ranked, images):
    im = images.set_index("image_index")
    counts = {"hit_at_one": 0, "positive_ranked_lower": 0, "positive_outside_top50": 0,
              "no_cross_view_gallery_positive": 0, "no_cross_view_candidate": 0}
    examples = {key: [] for key in counts}
    for query, whole in ranked.groupby("query", sort=False):
        view = im.loc[query, "orientation"]
        if view not in ("left", "right"):
            continue
        opposite = "right" if view == "left" else "left"
        cross = whole[whole.view.eq("cross_left_right")]
        refs = im[im.role.eq("gallery") & im.identity.eq(im.loc[query,"identity"]) & im.orientation.eq(opposite)]
        if cross.empty:
            result = "no_cross_view_candidate"
        elif cross.iloc[0].correct:
            result = "hit_at_one"
        elif cross.correct.any():
            result = "positive_ranked_lower"
        elif len(refs):
            result = "positive_outside_top50"
        else:
            result = "no_cross_view_gallery_positive"
        counts[result] += 1
        sample = {"query_image_id": str(im.loc[query, "image_id"]), "query_view": view,
                  "same_identity_opposite_gallery": len(refs)}
        if not cross.empty:
            top = cross.iloc[0]
            sample.update(top_gallery_image_id=str(im.loc[top.gallery, "image_id"]),
                          top_score=float(top.score), top_matches=int(top.matches),
                          top_affine_inliers=int(top.affine_inliers))
        if cross.correct.any():
            positive = cross[cross.correct].iloc[0]
            sample.update(best_positive_rank=int(np.flatnonzero(cross.correct.to_numpy())[0]+1),
                          positive_score=float(positive.score), positive_matches=int(positive.matches),
                          positive_affine_inliers=int(positive.affine_inliers))
        if len(examples[result]) < 5:
            examples[result].append(sample)
    cross = ranked[ranked.view.eq("cross_left_right")]
    summaries = {}
    for name, group in (("positive", cross[cross.correct]), ("negative", cross[~cross.correct])):
        summaries[name] = {"pairs": len(group)}
        for column in ("cosine", "matches", "affine_inliers", "median_confidence"):
            summaries[name][column + "_median"] = float(group[column].median()) if len(group) else None
    return {"query_outcomes": counts, "examples": examples, "cross_pair_medians": summaries}


def rerank_table(cache, graph_run_dir, parent, part, choice):
    method = choice["method"]
    candidate = known_gallery_ranking(cache, part)
    raw = cache.matches(LYNX, "raw", method)
    if part == "calib":
        config = parent["calib_extra_matches"]
        paths = [name for name in config if Path(name).parent.name == method]
        if len(paths) != 1 or sha256_file(graph_run_dir / paths[0]) != config[paths[0]]:
            raise ValueError(f"Expected a verified graph ablation Calib match shard for {method}")
        supplement = pd.read_csv(graph_run_dir / paths[0])
    else:
        supplement = cache.matches(LYNX, "rerank", method)
    stats = pd.concat([raw, supplement], ignore_index=True)
    stats = stats[stats.cap.eq(choice["keypoint_cap"])]
    table = candidate.merge(stats, on=KEYS, how="left", validate="one_to_one")
    if table.matches.isna().any():
        raise ValueError(f"Incomplete {part} Top-50 matching for {method}")
    table["local_probability"] = replay_calibrator(choice, table)
    return table


def lynx_calibrate(cache, graph_run_dir, parent, config):
    _, choices = cache.baseline_choices(LYNX)
    _, fit_pairs = cache.split(LYNX, "fit")
    images, _ = cache.split(LYNX, "calib")
    results, frozen = {}, {}
    for method, weight in parent["lynx_top50"].items():
        choice = choices[method]
        raw = cache.matches(LYNX, "raw", method)
        fit = identity_evaluation.attach_statistics(fit_pairs, raw[raw.cap.eq(choice["keypoint_cap"])])
        if fit is None:
            raise ValueError(f"No complete Lynx Fit scores for {method}")
        rules, support = fit_view_adjustment(fit, choice, config)
        table = rerank_table(cache, graph_run_dir, parent, "calib", choice)
        base_rank = rank_by_score(table, weight, None)
        original = summarize_ranked(base_rank)
        adjusted = summarize_ranked(rank_by_score(table, weight, rules)) if rules else None
        keep = bool(adjusted and
                    adjusted["cross_left_right"]["top1"] - original["cross_left_right"]["top1"]
                    >= config["min_calib_cross_top1_gain"] - 1e-12
                    and adjusted["cross_left_right"]["top5"] >= original["cross_left_right"]["top5"]
                    and adjusted["all_known"]["top1"] >= original["all_known"]["top1"]
                    and adjusted["all_known"]["top5"] >= original["all_known"]["top5"])
        results[method] = {"weight": weight, "fit": support, "normalization": rules, "baseline": original,
                           "experimental": adjusted, "accepted": keep, "baseline_diagnostic": diagnose(base_rank, images)}
        frozen[method] = {"weight": weight, "adjustment": rules if keep else None}
    return results, frozen


def lynx_holdout(cache, graph_run_dir, parent, frozen):
    _, choices = cache.baseline_choices(LYNX)
    images, _ = cache.split(LYNX, "holdout")
    results = {}
    for method, setting in frozen.items():
        table = rerank_table(cache, graph_run_dir, parent, "holdout", choices[method])
        original = rank_by_score(table, setting["weight"], None)
        ranked = rank_by_score(table, setting["weight"], setting["adjustment"])
        results[method] = {"baseline": summarize_ranked(original), "selected": summarize_ranked(ranked),
                           "diagnostic": diagnose(ranked, images)}
    return results
