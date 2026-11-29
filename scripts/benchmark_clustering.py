"""Evaluate the frozen pair scores with Calib-only graph ablations."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

import identity_evaluation
from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from graph_ablation import cluster_pair_metrics, edge_diagnostics, query_masks, sample_metrics
from candidate_graph import SALAMANDER, TURTLE
from benchmark_species_scoring import Study, logit, mixed, wins
from development_protocol import ROOT


def independent_anchors(matrix, gallery, references, method, threshold):
    """Cluster queries alone. Take a Gallery ID only if all links above the cut agree."""
    query = np.flatnonzero(~gallery)
    ref = np.flatnonzero(gallery)
    groups = identity_evaluation.cluster_predictions(matrix[np.ix_(query, query)], method, threshold)
    labels = np.array([f"group_{group}" for group in groups], dtype=object)
    direct = matrix[np.ix_(query, ref)] >= threshold
    stats = {"anchored_queries": 0, "ambiguous_query_clusters_kept_unanchored": 0,
             "clusters_with_multiple_gallery_ids": 0}
    for group in np.unique(groups):
        members = groups == group
        supported = np.unique(references[direct[members].any(axis=0)])
        if len(supported) == 1:
            labels[members] = f"reference_{supported[0]}"
            stats["anchored_queries"] += int(members.sum())
        elif len(supported) > 1:
            stats["ambiguous_query_clusters_kept_unanchored"] += 1
    return labels, stats


def evaluate_independent(matrix, images, samples, problem, case):
    start = perf_counter()
    threshold = case["threshold"]
    gallery = problem["gallery"]
    labels, anchors = independent_anchors(matrix, gallery, problem["identity"][gallery],
                                         case["clustering"], threshold)
    query = problem["query"]
    anchors["unknown_anchored_queries"] = int(sum(
        label.startswith("reference_") and not known for label, known in zip(labels, problem["known"][query])
    ))
    score = matrix[problem["a"], problem["b"]]
    truth = samples.same_id.to_numpy()
    sampled = samples.pair_sample.ne("").to_numpy()
    metrics = {}
    for scope, mask in query_masks(problem).items():
        use = mask[problem["a"]] & mask[problem["b"]] & sampled
        metrics[scope] = {
            "clustering": cluster_pair_metrics(problem["identity"][mask], labels[mask[query]]),
            "calibrated_pairs": sample_metrics(truth[use], score[use], threshold),
        }
    return {**case, "scores": metrics, "anchors": anchors,
            "graph": edge_diagnostics(images, problem, matrix, threshold),
            "evaluation_seconds": perf_counter() - start, "gpu_peak_allocated_mib": 0}


def score_replay(model_path, expected, study, features):
    if sha256_file(model_path) != expected:
        raise ValueError(f"species benchmark classifier changed: {model_path.name}")
    model = study.gbm.Booster(model_file=str(model_path))
    if model.feature_name() != list(features):
        raise ValueError("Classifier and Calib feature order disagree")
    return study.predict(model, features)


def ablate(study, images, samples, problem, a, b, score, control, thresholds, guard):
    start = perf_counter()
    original = dict(study.case)
    trials = {}
    for threshold in [original["threshold"], *thresholds]:
        study.case = {**original, "threshold": threshold}
        result = study.evaluate(score, a, b, samples, problem)
        trials[str(threshold)] = result
        print(f"joint threshold {threshold:.2f}  {mixed(result)}", flush=True)
    study.case = original
    replay = trials[str(original["threshold"])]
    if mixed(replay) != mixed(control):
        raise ValueError("Calib pair model changed during replay")
    allowed = [r for r in trials.values() if wins(r, replay, guard)]
    selected = max(allowed, key=lambda r: mixed(r)["ari"]) if allowed else replay
    matrix = np.eye(len(images), dtype=float)
    matrix[a,b] = matrix[b,a] = score
    method = {**original, "threshold": selected["clustering"]["threshold"]}
    independent = {"clustering": evaluate_independent(matrix, images, samples, problem, method)}
    improved = wins(independent, selected, guard)
    print(f"independent at {method['threshold']:.2f}  {mixed(independent)} accepted={improved}", flush=True)
    return {"joint_trials": trials, "threshold_selected": method["threshold"],
            "independent_at_selected_threshold": independent, "independent_accepted": improved,
            "best_calib_trial": independent if improved else selected,
            "cpu_seconds": perf_counter() - start}


def run(project, out):
    guard = load_json(ROOT / "configs/clustering_ablation.json")
    root = out.parent
    trials = {}
    out.mkdir(parents=True, exist_ok=False)
    for species, name in ((SALAMANDER, "salamander"), (TURTLE, "turtle")):
        study = Study(project, species)
        source = root / f"{name}_pairs_v1"
        before = load_json(source / "evaluation.json")
        if before["confirm_scored"] or before["reported_on"] != "calib":
            raise ValueError("Expected Calib-only input")
        comparison_pairs = None
        routes = {"selected_calib_booster": ("DINOv2", "Mega-T", "Mega-L")} if species == SALAMANDER else {
            "A_no_mega": ("DINOv2",), "B_mega_only_global": ("Mega-L",),
        }
        for route, descriptors in routes.items():
            print(f"{name} {route}", flush=True)
            _, _, features, a, b, samples, problem, _ = study.prepare(
                descriptors, routed=species == TURTLE, comparison_pairs=comparison_pairs,
            )
            if route == "A_no_mega":
                comparison_pairs = samples.loc[samples.pair_sample.ne("")].copy()
            if species == SALAMANDER:
                base, digest = before["selected_calib_score"], before["booster_sha256"]
            else:
                base = before["routes"][route]["evaluation"]
                digest = before["routes"][route]["fit_model_sha256"]
            score = score_replay(source / (route + ".txt"), digest, study, features)
            if species == SALAMANDER and before["calibration"]["accepted"]:
                fit = before["calibration"]["fit_oof"]
                z = fit["slope"] * logit(score)[:, 0] + fit["intercept"]
                score = 1 / (1 + np.exp(-z))
            result = ablate(study, study.images["calib"], samples, problem, a, b, score, base,
                            guard["thresholds"][name], guard)
            trials[route] = {**result, "paired_model_sha256": digest}
    store_json(out / "evaluation.json", {"reported_on": "calib", "confirm_scored": False,
               "official_inference": False, "guard": guard, "trials": trials})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", default="graph_ablation_v1")
    args = parser.parse_args()
    if Path(args.run).name != args.run or args.run in ("", ".", ".."):
        parser.error("--run must be a directory name")
    project = args.project.resolve()
    run(project, artifact_dir(project, "species_benchmark") / args.run)
