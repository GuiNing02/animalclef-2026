"""Compare pair scoring with explicit missing evidence on the development split."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import identity_evaluation
from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from benchmark_graphs import Evidence, BenchmarkCache, replay_calibrator
from graph_ablation import evaluate_graph
from candidate_graph import KEYS, components
from benchmark_embeddings import SPECIES, aligned_embeddings, fixed_components, retrieval, similarities


ROOT = Path(__file__).resolve().parents[1]
LOCAL = (
    "matches", "mean_confidence", "median_confidence", "match_ratio", "raw_coverage_a", "raw_coverage_b",
    "affine_inliers", "affine_inlier_ratio", "affine_error", "affine_coverage_a", "affine_coverage_b",
    "homography_inliers", "homography_inlier_ratio", "homography_error", "homography_coverage_a",
    "homography_coverage_b",
)


def feature_rows(edges, images, matrices, sources, *, only_graph):
    pos = pd.Series(np.arange(len(images)), index=images.image_index)
    a, b = edges.a.map(pos).to_numpy(), edges.b.map(pos).to_numpy()
    columns = {name: mat[a, b] for name, mat in matrices.items()}
    orientation = images.orientation.to_numpy()
    usable_pose = ~np.isin(orientation[a], ("", "unknown")) & ~np.isin(orientation[b], ("", "unknown"))
    columns.update(pose_present=usable_pose, same_view=usable_pose & (orientation[a] == orientation[b]),
                   cross_view=usable_pose & (orientation[a] != orientation[b]))
    states = {}
    raw = {}
    for choice, _, stats, _ in sources:
        prefix = choice["method"]
        attached = edges[KEYS].merge(stats, on=KEYS, how="left", validate="one_to_one")
        available = attached.matches.notna().to_numpy()
        if only_graph:
            available &= edges.graph_candidate.to_numpy()
        matched = attached.matches.fillna(0).to_numpy() > 0
        affine = attached.affine_inliers.fillna(0).to_numpy()
        homography = attached.homography_inliers.fillna(0).to_numpy()
        geometry = ((affine >= 3) & attached.affine_error.notna().to_numpy()) | (
            (homography >= 4) & attached.homography_error.notna().to_numpy()
        )
        columns[prefix + "_available"] = available
        columns[prefix + "_has_matches"] = available & matched
        columns[prefix + "_geometry_supported"] = available & geometry
        for name in LOCAL:
            columns[prefix + "_" + name] = np.where(available, attached[name].to_numpy(float), np.nan)
        states[prefix] = {"absent": int((~available).sum()), "computed_no_matches": int((available & ~matched).sum()),
                          "matched_no_geometry": int((available & matched & ~geometry).sum()),
                          "geometrically_supported": int((available & matched & geometry).sum())}
        raw[prefix] = (attached, available)
    return pd.DataFrame(columns, dtype=np.float32), states, raw


def training_pairs(sample, images, sources):
    table = sample.copy()
    indexed = images.set_index("image_index").identity
    new = [stats.loc[stats.a.isin(indexed.index) & stats.b.isin(indexed.index), KEYS] for _, _, stats, _ in sources]
    extra = pd.concat(new, ignore_index=True).drop_duplicates().merge(table[KEYS], on=KEYS, how="left", indicator=True)
    extra = extra.loc[extra._merge.eq("left_only"), KEYS]
    extra = extra.assign(same_id=extra.a.map(indexed).eq(extra.b.map(indexed)),
                         pair_sample="cached_train", graph_candidate=False)
    return pd.concat([table, extra], ignore_index=True)


def dense_edges(images, sampled):
    idx = images.image_index.to_numpy()
    a, b = np.triu_indices(len(idx), 1)
    edges = pd.DataFrame({"a": idx[a], "b": idx[b]})
    graph = sampled.loc[sampled.graph_candidate, KEYS].assign(graph_candidate=True)
    edges = edges.merge(graph, on=KEYS, how="left", validate="one_to_one")
    edges["graph_candidate"] = edges.graph_candidate.eq(True)
    return edges, a, b


def evaluated(prob, a, b, images, samples, problem, case, species, spec):
    dense = np.eye(len(images), dtype=float)
    dense[a, b] = dense[b, a] = prob
    sampled = dense[problem["a"], problem["b"]]
    stats, _ = evaluate_graph(images, samples, problem, Evidence(dense, sampled), case)
    return {"clustering": stats, "retrieval": retrieval(dense, images, species, spec["retrieval_k"])}


def inherited_local(raw, sources, saved_models):
    local = None
    weight_available = None
    for choice, weight, _, _ in sources:
        if not weight:
            continue
        attached, present = raw[choice["method"]]
        if local is None:
            local = np.zeros(len(attached), dtype=float)
            weight_available = np.zeros(len(attached), dtype=float)
        run = {**choice, "parameters": saved_models[choice["method"]]}
        if present.any():
            local[present] += weight * replay_calibrator(run, attached[present])
        weight_available[present] += weight
    return local, weight_available


def run_species(project, cache, arrays, spec, classifier, round1, output, species, frozen):
    import lightgbm as gbm

    table_dir = round1 / species
    old = load_json(round1 / "summary.json")["species"][species]
    _, old_choices = cache.baseline_choices(species)
    case = frozen["species"][species]["recommended_case"]
    weight, role_choices = components(old_choices, case["model"])
    sources = fixed_components(cache, project, species, role_choices)
    data = {role: pd.read_csv(table_dir / role / "images.csv", keep_default_na=False) for role in ("fit", "calib")}
    samples = {role: pd.read_csv(table_dir / role / "pairs.csv", keep_default_na=False) for role in data}
    if set(data["fit"].identity) & set(data["calib"].identity):
        raise ValueError(f"Fit and Calib share an identity for {species}")
    fit = training_pairs(samples["fit"], data["fit"], sources)
    matrices = {role: similarities(arrays, images) for role, images in data.items()}
    train, train_states, _ = feature_rows(fit, data["fit"], matrices["fit"], sources, only_graph=False)
    edges, a, b = dense_edges(data["calib"], samples["calib"])
    calib, calib_states, raw = feature_rows(edges, data["calib"], matrices["calib"], sources, only_graph=True)
    problem = identity_evaluation.world(data["calib"], samples["calib"], arrays["DINOv2"])
    y = fit.same_id.to_numpy()
    if not 0 < y.sum() < len(y):
        raise ValueError(f"Pair fitting requires both classes for {species}")

    dest = output / species
    dest.mkdir()
    fit[KEYS + ["same_id", "pair_sample"]].to_csv(dest / "fit_pairs.csv", index=False)
    geom_params = {item["method"]: item["parameters"] for item in old["local_models"]}
    local, available_weights = inherited_local(raw, sources, geom_params)
    metrics = {}
    for feature in ("DINOv2", "Mega-T", "Mega-L"):
        simple = fit.assign(cosine=train[feature].to_numpy())
        for mode in ("logistic", "isotonic"):
            predictor, metadata = identity_evaluation.fit_calibration(simple, "dino", mode)
            dense_global = predictor(None, calib[feature].to_numpy()[:, None])
            score = weight * dense_global + local
            key = f"{feature}-{mode}-fixed"
            metrics[key] = evaluated(score, a, b, data["calib"], samples["calib"], problem, case, species, spec)
            metrics[key]["global_calibration"] = metadata
    scaler = StandardScaler().fit(train.fillna(0))
    lr = LogisticRegression(max_iter=500, random_state=spec["partition_seed"]).fit(scaler.transform(train.fillna(0)), y)
    logistic = lr.predict_proba(scaler.transform(calib.fillna(0)))[:, 1]
    store_json(dest / "logistic.json", {"features": list(train), "missing_fill": 0.,
               "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
               "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])})
    metrics["multi_logistic"] = evaluated(logistic, a, b, data["calib"], samples["calib"], problem, case, species, spec)

    trainset = gbm.Dataset(train.to_numpy(), label=y.astype(np.int8), feature_name=list(train))
    booster = gbm.train(classifier["parameters"], trainset, num_boost_round=classifier["rounds"])
    prob = booster.predict(calib.to_numpy(), num_threads=classifier["parameters"]["num_threads"])
    booster.save_model(str(dest / "lightgbm.txt"))
    metrics["lightgbm"] = evaluated(prob, a, b, data["calib"], samples["calib"], problem, case, species, spec)
    for name, result in metrics.items():
        print(species, name, round(result["clustering"]["scores"]["mixed_query"]["clustering"]["ari"], 5), flush=True)
    metrics_for_adaptive = (local, available_weights, edges, a, b, calib, data, samples, problem, case)
    return {"scores": metrics, "fit_pairs": len(fit), "fit_positives": int(y.sum()),
            "fit_pair_sources": fit.pair_sample.value_counts().to_dict(),
            "fit_local_evidence": train_states, "calib_dense_local_evidence": calib_states,
            "features": list(train), "booster_model_sha256": sha256_file(dest / "lightgbm.txt")}, metrics_for_adaptive


def run_adaptive(spec, species, results, payload):
    local, available_weights, _, a, b, features, data, samples, problem, case = payload
    comparison = {}
    for feature in ("DINOv2", "Mega-T", "Mega-L"):
        name = f"{feature}-logistic-fixed"
        base = results["scores"][name]
        world = {"calibrator": "logistic", "parameters": base["global_calibration"]}
        w = results["global_weight"]
        global_prob = replay_calibrator(world, dense=features[feature].to_numpy()[:, None])
        score = (w * global_prob + local) / (w + available_weights)
        after = evaluated(score, a, b, data["calib"], samples["calib"], problem, case, species, spec)
        comparison[feature] = {"fixed": base, "available_feature_normalization": after}
        print(species, "adaptive", feature,
              round(after["clustering"]["scores"]["mixed_query"]["clustering"]["ari"], 5), flush=True)
    return comparison


def compare(project):
    import lightgbm

    start = perf_counter()
    root = artifact_dir(project, "embedding_benchmark")
    round1 = root / "round1"
    setup = load_json(round1 / "summary.json")
    output = root / "pair_round1"
    if output.exists():
        raise FileExistsError(output)
    frozen = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
    opts = load_json(ROOT / "configs/embedding_benchmark.json")
    classifier = load_json(ROOT / "configs/pair_scoring_benchmark.json")
    if classifier["package"] != f"lightgbm=={lightgbm.__version__}":
        raise ValueError("Unexpected isolated LightGBM version")
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), frozen["options"])
    arrays, hashes = aligned_embeddings(project, root, cache)
    if hashes != setup["embedding_sha256"]:
        raise ValueError("Pair experiment uses different embeddings from round one")
    output.mkdir()
    results, contexts = {}, {}
    for species in SPECIES:
        row, context = run_species(project, cache, arrays, opts, classifier, round1, output, species, frozen)
        row["global_weight"] = setup["species"][species]["baseline_global_weight"]
        results[species] = row
        contexts[species] = context
    store_json(output / "classifier_summary.json", {
        "species": results, "dependency": classifier, "embedding_round_sha256": sha256_file(round1 / "summary.json"),
        "scope": "identity-disjoint Fit and Calib only; no Confirm or official scoring",
        "seconds": perf_counter() - start,
    })
    adaptive = {species: run_adaptive(opts, species, results[species], contexts[species]) for species in SPECIES}
    store_json(output / "missing_evidence_summary.json", {
        "species": adaptive, "policy": "Missing local contributions removed from denominator. "
                                      "Computed no-match contributions remain observed and are not dropped.",
        "no_threshold_changes": True, "confirm_scored": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    args = parser.parse_args()
    compare(args.project)
