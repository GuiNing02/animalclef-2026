"""Freeze Calib choices, evaluate Confirm once and export official predictions locally."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from phase2_eval import cluster_predictions
from phase2_features import cuda, load_json, sha256_file, store_json
from phase3_diagnostics import overlap, size_profile
from phase3_graph import ranked_neighbors
from phase4_candidates import KEYS, TEXAS, edge_frame, keys
from phase4_inference import official_nodes
from phase5_submission import PREDICTION_COLUMNS, convert
from phase6_benchmark import partition_view, similarities
from phase6_megadescriptor import Images, extract, model_mega
from phase7_protocol import ROOT
from phase8_benchmark import ClusterEvaluation, SCORE_CONFIG, dense_score, guard
from phase8_evidence import (
    CONFIG, SPECIES, complete_jobs, gpu_tasks, immutable_frame, make_candidates, prepare_jobs,
    preexisting_sources, setup, write_frame,
)


RELEASE_CONFIG = ROOT / "configs/phase8/release.json"


def freeze(folder):
    summary = folder / "calib_summary.json"
    report = load_json(summary)
    if report["confirm_scored"] or report["reported_on"] != "calib":
        raise ValueError("Expected a Calib-only benchmark")
    if report["scoring_config_sha256"] != sha256_file(SCORE_CONFIG):
        raise ValueError("Scoring config differs from Calib")
    if report["evidence_sha256"] != sha256_file(folder / "evidence_completed.json"):
        raise ValueError("Completed local evidence differs from Calib")
    policy = load_json(RELEASE_CONFIG)
    model_table = {}
    for species, metrics in report["species"].items():
        table = folder / "models" / species / "scoring_models.json"
        models = load_json(table)
        builds = {"fit_only_baseline": metrics["fit_only_baseline"]}
        if metrics["advances_to_confirm"]:
            builds["challenger"] = metrics["calib_candidate"]
        model_table[species] = {
            "model_file_sha256": sha256_file(table),
            "builds": {key: {field: trial[field] for field in
                             ("scoring_model", "candidate_plan", "threshold", "method")}
                       for key, trial in builds.items()},
            "scoring_model_payloads": {v["scoring_model"]: models[v["scoring_model"]] for v in builds.values()},
        }
    plan = {
        "scope": "selected_on_calib", "calib_sha256": sha256_file(summary),
        "calib_evidence_sha256": report["evidence_sha256"], "release_config_sha256": sha256_file(RELEASE_CONFIG),
        "development_config_sha256": sha256_file(CONFIG), "scoring_config_sha256": sha256_file(SCORE_CONFIG),
        "policy": policy, "species": model_table,
    }
    path = folder / "frozen_config.json"
    if path.exists():
        if load_json(path) != plan:
            raise ValueError("Cannot modify an existing Phase 8 freeze")
    else:
        store_json(path, plan)
    return plan


def needed_methods(model):
    if model["type"] == "fixed":
        return {row["method"] for row in model["locals"]}
    return set(model["local_methods"])


def required_encoders(model, build):
    names = set(model["globals"])
    if needed_methods(model):
        names.update(("DINOv2", "Mega-T", "Mega-L") if build["candidate_plan"].startswith("blend_")
                     else ("DINOv2",))
    return names


def compute_for_builds(project, folder, stage, species, images, arrays, config, p4, cache, frozen):
    location = folder / stage
    known = frozen["species"][species]
    dest = folder / "models" / species
    if sha256_file(dest / "scoring_models.json") != known["model_file_sha256"]:
        raise ValueError(f"Frozen model configuration changed: {species}")
    views = {}
    models = known["scoring_model_payloads"]
    builds = known["builds"]
    required = set().union(*(required_encoders(models[b["scoring_model"]], b) for b in builds.values()))
    matrices = similarities({name: arrays[name] for name in sorted(required)}, images)
    old = preexisting_sources(cache, project, species, *baseline_inputs(cache, p4, species))
    work = {}
    cache_overlays = {}
    for role, build in builds.items():
        model = models[build["scoring_model"]]
        local = needed_methods(model)
        name = build["candidate_plan"]
        if local:
            rank, size = name.split("_")
            plan_options = {**config, "calib_neighbors": [int(size)], "candidate_rankers": {species: [rank]}}
            view = images[["image_index", "orientation", "role", "identity"]].copy()
            view.loc[view.role.ne("gallery"), "identity"] = ""
            edges = make_candidates(view, matrices, species, "calib", plan_options)[name]
            for method in local:
                work.setdefault(method, set()).update(keys(edges))
        else:
            edges = edge_frame(set())
        immutable_frame(location / "candidates" / species / f"{role}.csv", edges)
        views[role] = (build, model, edges)

    jobs = []
    for choice, historic in old:
        method = choice["method"]
        if method not in work:
            continue
        previous = folder / "matches" / species / method
        phase4 = project / "artifacts/phase4/official_only_v1/inference/work" / species / method
        cache_overlays[method] = [previous / "new_descriptors.h5", phase4 / "new_descriptors.h5"]
        known_matches = [historic, pd.read_csv(previous / "complete.csv.gz")]
        for path in sorted(phase4.glob("part_*.csv.gz")):
            meta = load_json(path.with_suffix(".json"))
            if meta["variant"] == choice["variant"] and meta["keypoint_caps"] == [choice["keypoint_cap"]]:
                known_matches.append(pd.read_csv(path))
        table = pd.concat(known_matches, ignore_index=True).drop_duplicates(KEYS)
        jobs.extend(prepare_jobs(project, location, config, p4, cache, species, edge_frame(work[method]),
                                  [(choice, table)], supplemental=cache_overlays))
    resources = complete_jobs(jobs, config)
    choices = {choice["method"]: choice for choice, _ in old}
    observed = [
        (choices[method], 0., pd.read_csv(location / "matches" / species / method / "complete.csv.gz"), None)
        for method in work
    ]
    # Reproduce Fit feature order for any multi-local classifier.
    observed.sort(key=lambda item: list(choices).index(item[0]["method"]))
    dense = {}
    for role, (build, model, edges) in views.items():
        for choice, _, table, _ in observed:
            if choice["method"] in needed_methods(model) and not keys(edges) <= keys(table):
                raise ValueError(f"Incomplete {stage} evidence: {species}/{choice['method']}")
        dense[role] = dense_score(model, images, matrices, edges, observed, dest)
    return dense, resources


def baseline_inputs(cache, p4, species):
    return cache.baseline_choices(species)[1], p4["species"][species]["graph_case"]


def confirm(project):
    folder = project / "artifacts/phase8"
    frozen = freeze(folder)
    target = folder / "confirm"
    target.mkdir(exist_ok=True)
    freeze_hash = sha256_file(folder / "frozen_config.json")
    receipt = target / "results.json"
    if receipt.exists():
        if load_json(receipt)["frozen_sha256"] != freeze_hash:
            raise ValueError("Confirm was already completed for a different freeze")
        return
    config, _, audit, p4, cache, arrays, _ = setup(project)
    path = project / "artifacts/phase6/splits/assignments.csv"
    if sha256_file(path) != audit["assignment_sha256"]:
        raise ValueError("Confirm assignments differ from the identity audit")
    rows = pd.read_csv(path, keep_default_na=False)
    rows = rows[rows.partition.eq("confirm")]
    reports = {}
    for species in SPECIES:
        existing = target / f"{species}.json"
        if existing.exists():
            value = load_json(existing)
            if value["frozen_sha256"] != freeze_hash:
                raise ValueError("Confirm result and freeze disagree")
            reports[species] = value
            continue
        # Keep role assignment independent of Phase 8 cache progress.
        readiness = np.zeros(len(cache.rows), dtype=bool)
        cohort = rows[rows.dataset.eq(species)]
        rng = np.random.default_rng(config["seed"])
        images = partition_view(cohort, readiness, len(cohort), rng, gallery=True)
        immutable_frame(target / f"{species}_rows.csv", images)
        scores, resources = compute_for_builds(project, folder, "confirm", species, images, arrays,
                                               config, p4, cache, frozen)
        builds = frozen["species"][species]["builds"]
        evaluator = ClusterEvaluation(images)
        metrics = {}
        for name, matrix in scores.items():
            build = builds[name]
            selected = evaluator.run(matrix, [build["method"]], [build["threshold"]])[0]
            metrics[name] = {**selected, "details": evaluator.details(matrix, build["threshold"], species)}
        eligible = "challenger" in metrics and guard(metrics["challenger"], metrics["fit_only_baseline"],
                                                      species, config["selection"], "confirm")
        reports[species] = {
            "frozen_sha256": freeze_hash, "images": len(images), "identities": int(images.identity.nunique()),
            "gallery": int(images.role.eq("gallery").sum()), "metrics": metrics,
            "adopt_challenger": bool(eligible), "resources": resources,
        }
        store_json(existing, reports[species])
        print(species, "adopt challenger", eligible, flush=True)
    store_json(receipt, {"frozen_sha256": freeze_hash, "assignment_sha256": audit["assignment_sha256"],
                         "species": reports, "official_test_scored": False})


def mega_worker(spec_file, _, shard):
    spec = load_json(spec_file)
    path = spec_file.parent
    source = path / "rows.csv"
    rows = pd.read_csv(source, keep_default_na=False, dtype={"image_id": str}).iloc[shard::spec["parts"]]
    name = f"part_{shard:02d}_of_{spec['parts']:02d}"
    dest = path / f"{name}.npz"
    if dest.is_file():
        metadata = load_json(path / f"{name}.json")
        if metadata["sha256"] != sha256_file(dest) or metadata["image_rows_sha256"] != sha256_file(source):
            raise ValueError(f"Stale MegaDescriptor official shard {dest}")
        return
    torch = cuda()
    model, provenance = model_mega(Path(spec["phase6"]), spec["model"], torch)
    images = Images(rows, Path(spec["raw"]), spec["model"]["size"])
    extract(model, torch, images, rows, path, shard, spec["parts"], spec["model"], provenance, sha256_file(source))


def add_official_mega(project, folder, config, arrays, required, raw):
    settings = load_json(ROOT / "configs/phase6/official_only.json")
    tasks = []
    shards = {}
    for name, selected in required.items():
        if not name.startswith("Mega-") or selected.empty:
            continue
        path = folder / "official" / "global" / name
        rows = selected.drop_duplicates("image_index").sort_values("image_index")
        if not rows.split.eq("test").all() or rows.identity.ne("").any():
            raise ValueError("Expected only official unlabeled images for additional inference")
        immutable_frame(path / "rows.csv", rows[["image_index", "path", "image_id"]])
        spec = {"parts": min(5, len(rows)), "phase6": str(project / "artifacts/phase6"), "raw": str(raw),
                "model": settings["mega"][name[-1]]}
        manifest = path / "job.json"
        if manifest.exists() and load_json(manifest) != spec:
            raise ValueError("Official MegaDescriptor plan changed")
        store_json(manifest, spec)
        tasks.extend((manifest, "mega", i) for i in range(spec["parts"]))
        shards[name] = (path, spec, rows)
    gpu_tasks(tasks, config, script=Path(__file__))
    for name, (path, spec, rows) in shards.items():
        resources = []
        for i in range(spec["parts"]):
            shard = path / f"part_{i:02d}_of_{spec['parts']:02d}.npz"
            facts = load_json(shard.with_suffix(".json"))
            if sha256_file(shard) != facts["sha256"]:
                raise ValueError("Official MegaDescriptor output corrupted")
            with np.load(shard, allow_pickle=False) as cache:
                index = cache["image_index"]
                features = cache["embeddings"]
                if not np.array_equal(index, rows.iloc[i::spec["parts"]].image_index):
                    raise ValueError("Official MegaDescriptor row map changed")
                arrays[name][index] = features / np.linalg.norm(features, axis=1, keepdims=True)
            resources.append(facts)
        store_json(path / "resources.json", resources)


def official_rows(images, labels, species):
    results = images.loc[images.role.eq("query"), ["image_id", "dataset", "image_index"]].copy()
    results["label"] = labels
    anchored = results.label.str.startswith("reference_")
    novel = results.loc[~anchored].groupby("label").image_index.min()
    results["identity_source"] = np.where(anchored, "gallery", "novel_cluster")
    results["predicted_identity"] = results.label.str.removeprefix("reference_")
    results.loc[~anchored, "predicted_identity"] = results.loc[~anchored, "label"].map(novel).map(
        lambda index: f"{species}::novel::{int(index)}"
    )
    return results[list(PREDICTION_COLUMNS)]


def texas_report(project, images, arrays, cache, policy):
    if len(images) != 274 or images.identity.ne("").any():
        raise ValueError("Expected 274 unlabeled Texas queries")
    stats = cache.matches(TEXAS, "raw", "aliked")
    stats = stats[stats.cap.eq(1024)]
    ids = images.image_index.to_numpy()
    if len(stats) != 37401 or set(stats.a).union(stats.b) != set(ids):
        raise ValueError("Texas cached pair grid is incomplete")
    idx = pd.Series(np.arange(len(ids)), index=ids)
    a, b = stats.a.map(idx).to_numpy(), stats.b.map(idx).to_numpy()
    loc = np.eye(len(ids))
    loc[a, b] = loc[b, a] = stats.median_confidence * np.clip(
        stats.affine_inliers / cache.options["texas"]["support_count"], 0, 1,
    )
    scores = similarities({k: arrays[k] for k in ("DINOv2", "Mega-L")}, images)
    scores = {name: (1 + matrix) / 2 for name, matrix in scores.items()}
    w = policy["global_local_weight"]
    scores["Mega-L + ALIKED"] = (1 - w) * scores["Mega-L"] + w * loc
    scores["ALIKED"] = loc
    historic = project / "artifacts/phase3/official_only_v1/texas/summary.json"
    ref = load_json(historic)["reference_config"]
    # Keep alternatives at the baseline edge budget. No labels or leaderboard feedback enter the cut.
    upper = np.triu_indices(len(ids), 1)
    n_edges = int((loc[upper] >= ref["threshold"]).sum())
    base_neighbors = ranked_neighbors(loc, ids, policy["neighbor_k"])
    outcomes = {}
    for name, score in scores.items():
        cut = ref["threshold"] if name == "ALIKED" else float(np.sort(score[upper])[-max(1, n_edges)])
        neighbors = ranked_neighbors(score, ids, policy["neighbor_k"])
        edges = {(row, int(col)) for row, choices in enumerate(neighbors) for col in choices}
        labels = cluster_predictions(score, ref["clustering"], cut)
        outcomes[name] = {"threshold": cut, "size_profile": size_profile(labels),
                          "active_pairs": int((score[upper] >= cut).sum()),
                          "reciprocity": sum((j, i) in edges for i, j in edges) / max(1, len(edges)),
                          "top_k_jaccard_with_aliked": overlap(base_neighbors, neighbors)}
    return {"images": len(images), "matched_pairs": len(stats), "trials": outcomes,
            "retained_phase5": policy["retain_phase5"], "supervised_metrics": None}


def official(project, raw):
    begin = perf_counter()
    folder = project / "artifacts/phase8"
    frozen = freeze(folder)
    receipt = load_json(folder / "confirm/results.json")
    freeze_hash = sha256_file(folder / "frozen_config.json")
    if receipt["frozen_sha256"] != freeze_hash:
        raise ValueError("Cannot infer from a config which has not passed the Confirm protocol")
    config, _, _, p4, cache, arrays, _ = setup(project)
    phase6 = load_json(project / "artifacts/phase6/run_manifest.json")
    baseline = project / "artifacts/phase4/official_only_v1/inference/final_predictions.csv"
    phase5 = project / "artifacts/phase5/submission/submission.csv"
    if sha256_file(baseline) != phase6["phase5_predictions_sha256"] or sha256_file(phase5) != phase6["phase5_submission_sha256"]:
        raise ValueError("Phase 5 baseline changed")
    old = pd.read_csv(baseline, keep_default_na=False)
    official_sets = {}
    required = {}
    for species, record in receipt["species"].items():
        if not record["adopt_challenger"]:
            continue
        masks = [np.zeros(len(cache.rows), dtype=bool)]
        images = official_nodes(cache, species, masks, {"reference_per_identity": config["max_references_per_id"]})
        official_sets[species] = images
        entry = frozen["species"][species]
        build = entry["builds"]["challenger"]
        for name in required_encoders(entry["scoring_model_payloads"][build["scoring_model"]], build):
            required.setdefault(name, []).append(images[images.role.eq("query")])
    texas = cache.audit[cache.audit.dataset.eq(TEXAS)].reset_index().sort_values("image_index")
    required.setdefault("Mega-L", []).append(texas)
    add_official_mega(project, folder, config, arrays,
                      {name: pd.concat(parts, ignore_index=True) for name, parts in required.items()}, raw)
    store_json(folder / "official/texas_structure.json", texas_report(project, texas, arrays, cache,
               frozen["policy"]["texas"]))
    prediction = [old[~old.dataset.isin(official_sets)]]
    report = {}
    for species, images in official_sets.items():
        entry = frozen["species"][species]
        active = {**frozen, "species": {species: {**entry, "builds": {"challenger": entry["builds"]["challenger"]}}}}
        scores, resources = compute_for_builds(project, folder, "official", species, images, arrays,
                                               config, p4, cache, active)
        build = entry["builds"]["challenger"]
        labels, anchors = ClusterEvaluation(images).labels(scores["challenger"], build["method"], build["threshold"])
        annotated = official_rows(images, labels, species)
        prediction.append(annotated)
        report[species] = {"queries": len(annotated), "anchors": anchors, "resources": resources}
    pred = pd.concat(prediction, ignore_index=True).sort_values("image_id").reset_index(drop=True)
    path = folder / "official/final_predictions.csv"
    immutable_frame(path, pred)
    target = folder / "official/submission"
    result = (load_json(target / "submission_validation.json") if target.exists() else
              convert(path, raw, load_json(ROOT / "configs/phase5/official_only.json"), target))
    if result["raw_predictions_sha256"] != sha256_file(path) or result["submission_sha256"] != sha256_file(target / "submission.csv"):
        raise ValueError("Official submission export has changed")
    store_json(path.parent / "inference.json", {
        "frozen_sha256": freeze_hash, "queries": len(pred), "wall_seconds": perf_counter() - begin,
        "updates": report, "fallback_species": sorted(set(old.dataset) - set(official_sets)),
        "official_test_labels": None, "kaggle_submitted": False,
        "validation": result,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "confirm", "official"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--project", required=True, type=Path)
        if name == "official":
            cmd.add_argument("--raw", required=True, type=Path)
    cmd = commands.add_parser("worker")
    cmd.add_argument("job", type=Path)
    cmd.add_argument("operation", choices=("mega",))
    cmd.add_argument("shard", type=int)
    args = parser.parse_args()
    if args.command == "freeze":
        freeze(args.project.resolve() / "artifacts/phase8")
    elif args.command == "confirm":
        confirm(args.project.resolve())
    elif args.command == "official":
        official(args.project.resolve(), args.raw.resolve())
    else:
        mega_worker(args.job, args.operation, args.shard)
