"""Compare Fit-only scoring and candidate budgets with complete local evidence."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import identity_evaluation
from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from benchmark_graphs import replay_calibrator
from graph_ablation import cluster_pair_metrics, sample_metrics
from candidate_graph import KEYS, LYNX, SALAMANDER, TURTLE, components, edge_frame, keys
from benchmark_embeddings import retrieval, similarities
from benchmark_pair_scoring import feature_rows
from benchmark_clustering import independent_anchors
from development_protocol import ROOT, round1_cohort
from complete_local_matches import CONFIG, SPECIES, make_candidates, preexisting_sources, setup


SCORE_CONFIG = ROOT / "configs/release_scoring.json"


def labels_for(images, edges):
    truth = images.set_index("image_index").identity
    return edges.assign(same_id=edges.a.map(truth).eq(edges.b.map(truth)), pair_sample="release_candidates")


def load_plan(folder, species, role, name):
    frame = pd.read_csv(folder / "candidates" / species / role / f"{name}.csv")
    if not frame.a.lt(frame.b).all() or frame.duplicated(KEYS).any():
        raise ValueError("Invalid candidate list")
    return frame


def coords(images, edges):
    index = pd.Series(np.arange(len(images)), index=images.image_index)
    return edges.a.map(index).to_numpy(dtype=np.int64), edges.b.map(index).to_numpy(dtype=np.int64)


def all_edges(images):
    indices = images.image_index.to_numpy()
    if np.any(np.diff(indices) <= 0):
        raise ValueError("Image rows must be in stable image_index order")
    a, b = np.triu_indices(len(images), 1)
    return pd.DataFrame({"a": indices[a], "b": indices[b]}), a, b


def complete_tables(folder, species, originals, coverage):
    for choice, old in originals:
        name = choice["method"]
        file = folder / "matches" / species / name / "complete.csv.gz"
        sealed = coverage["sources"][f"{species}/{name}"]
        if sha256_file(file) != sealed["completed_sha256"]:
            raise ValueError(f"Changed full match table: {file}")
        table = pd.read_csv(file)
        if not table.cap.eq(choice["keypoint_cap"]).all() or table.duplicated(KEYS).any():
            raise ValueError(f"Wrong cap or duplicate keys in {file}")
        yield (choice, 0., table, None), (choice, 0., old, None)


def fitted_calibrator(pairs, geometry, preferred, *, min_slope=0.0):
    mode = preferred
    if not len(pairs) or pairs.same_id.nunique() < 2:
        raise ValueError(f"Fit-only {geometry} requires both labels")
    _, fit = identity_evaluation.fit_calibration(pairs, geometry, mode)
    slope = None
    if geometry == "dino" and mode == "logistic":
        params = fit["parameters"]
        slope = params["coef"][0] / params["scale"][0]
        if slope <= min_slope:
            mode = "isotonic"
            _, fit = identity_evaluation.fit_calibration(pairs, geometry, mode)
    return {"calibrator": mode, "parameters": fit, "original_logistic_slope": slope}


def score_fixed(model, matrices, candidates, images, tables):
    cosine = sum(matrices[key] * weight for key, weight in model["globals"].items())
    if model["global_calibrator"]["calibrator"] == "cosine":
        dense = np.clip((1.0 + cosine) / 2.0, 0., 1.).astype(np.float64)
    else:
        dense = replay_calibrator(model["global_calibrator"], dense=cosine).reshape(cosine.shape)
    dense *= model["global_weight"]
    for branch in model["locals"]:
        attachments = candidates.merge(tables[branch["method"]], on=KEYS, how="inner", validate="one_to_one")
        ia, ib = coords(images, attachments)
        local = branch["weight"] * replay_calibrator(branch["calibration"], attachments)
        dense[ia, ib] += local
        dense[ib, ia] += local
    dense = (dense + dense.T) * .5
    np.fill_diagonal(dense, 1.)
    return dense


def recipe(choices, graph, fit_images, fit_pairs, fit_candidates, tables, fit_cos, *, historical, spec):
    weight, variants = components(choices, graph["model"])
    if historical:
        global_cal = choices["dinov2"]
    else:
        a, b = coords(fit_images, fit_pairs)
        global_cal = fitted_calibrator(fit_pairs.assign(cosine=fit_cos[a, b]), "dino",
                                       "logistic", min_slope=spec["mono_slope_floor"])
    models = []
    for branch, local_weight in variants:
        method = branch["method"]
        if historical:
            cal = branch
        else:
            selected = labels_for(fit_images, fit_candidates).merge(tables[method], on=KEYS, validate="one_to_one")
            cal = fitted_calibrator(selected, branch["geometry"], branch["calibrator"])
        models.append({"method": method, "weight": local_weight, "calibration": cal})
    return {"type": "fixed", "globals": {"DINOv2": 1.}, "global_weight": weight,
            "global_calibrator": global_cal, "locals": models}


def model_pairs(fit, candidates, old_fit, ratio, seed):
    """Dense background sampled from the same candidate mechanism as inference."""
    edges, _, _ = all_edges(fit)
    sampled = keys(candidates)
    possible = np.flatnonzero(~edges.set_index(KEYS).index.isin(candidates.set_index(KEYS).index))
    rng = np.random.default_rng(seed)
    take = rng.choice(possible, size=min(len(possible), ratio * len(candidates)), replace=False)
    extras = edges.iloc[take]
    hard = old_fit.loc[old_fit.pair_sample.ne(""), KEYS]
    wanted = edge_frame(sampled | keys(extras) | keys(hard))
    wanted = labels_for(fit, wanted)
    wanted["graph_candidate"] = wanted.set_index(KEYS).index.isin(candidates.set_index(KEYS).index)
    return wanted


def fit_pair_model(kind, pairs, images, matrices, sources, file, classifier_config):
    x, counts, _ = feature_rows(pairs, images, matrices, sources, only_graph=True)
    truth = pairs.same_id.to_numpy()
    if not 0 < truth.sum() < len(truth):
        raise ValueError("Fit-only pair classifier needs both classes")
    payload = {"type": kind, "features": list(x), "globals": list(matrices),
               "local_methods": [choice["method"] for choice, *_ in sources],
               "fit_pairs": len(pairs), "fit_positives": int(truth.sum()), "fit_evidence": counts}
    if kind == "logistic":
        scal = StandardScaler().fit(x.fillna(0.))
        model = LogisticRegression(max_iter=500, random_state=classifier_config["parameters"]["seed"])
        model.fit(scal.transform(x.fillna(0.)), truth)
        payload.update(center=scal.mean_.tolist(), scale=scal.scale_.tolist(),
                       coef=model.coef_[0].tolist(), intercept=float(model.intercept_[0]))
    else:
        import lightgbm
        if f"lightgbm=={lightgbm.__version__}" != classifier_config["package"]:
            raise ValueError("embedding benchmark LightGBM version required")
        data = lightgbm.Dataset(x.to_numpy(), label=truth.astype(np.int8), feature_name=list(x))
        model = lightgbm.train(classifier_config["parameters"], data, num_boost_round=classifier_config["rounds"])
        model.save_model(str(file))
        payload.update(booster=file.name, booster_sha256=sha256_file(file),
                       threads=classifier_config["parameters"]["num_threads"])
    return payload


def dense_score(model, images, matrices, candidates, sources, weights):
    table = {choice["method"]: stats for choice, _, stats, _ in sources}
    if model["type"] == "fixed":
        return score_fixed(model, matrices, candidates, images, table)
    pairs, a, b = all_edges(images)
    pairs["graph_candidate"] = pairs.set_index(KEYS).index.isin(candidates.set_index(KEYS).index)
    bank = {key: matrices[key] for key in model["globals"]}
    source = [value for value in sources if value[0]["method"] in model["local_methods"]]
    features, _, _ = feature_rows(pairs, images, bank, source, only_graph=True)
    if list(features) != model["features"]:
        raise ValueError("Pair feature schema changed")
    if model["type"] == "logistic":
        normalized = (features.fillna(0.).to_numpy() - model["center"]) / model["scale"]
        probability = expit(normalized @ model["coef"] + model["intercept"])
    else:
        import lightgbm
        booster = weights / model["booster"]
        if sha256_file(booster) != model["booster_sha256"]:
            raise ValueError("Stale LightGBM model")
        probability = lightgbm.Booster(model_file=str(booster)).predict(
            features.to_numpy(), num_threads=model["threads"],
        )
    result = np.eye(len(images), dtype=np.float64)
    result[a, b] = result[b, a] = probability
    return result


@dataclass
class ClusterEvaluation:
    images: pd.DataFrame

    def __post_init__(self):
        data = self.images
        self.truth = data.identity.to_numpy()
        self.gallery = data.role.eq("gallery").to_numpy()
        self.query = ~self.gallery
        self.known = data.known.to_numpy(dtype=bool)[self.query]
        self.groups = {"mixed_query": np.ones(self.query.sum(), dtype=bool),
                       "known_query": self.known, "unknown_query": ~self.known}
        self.problem = {"gallery": self.gallery, "query": self.query, "identity": self.truth}
        truth = self.truth[self.query]
        self.a, self.b = np.triu_indices(len(truth), 1)
        self.positive = truth[self.a] == truth[self.b]

    def coverage(self, candidates, sources, prior):
        a, b = coords(self.images, candidates)
        total = int((self.query[a] | self.query[b]).sum())
        pos = (self.query[a] | self.query[b]) & (self.truth[a] == self.truth[b])
        pairs, ia, ib = all_edges(self.images)
        pos_all = (self.query[ia] | self.query[ib]) & (self.truth[ia] == self.truth[ib])
        possible = int(pos_all.sum())
        coverage = {"edges": len(candidates), "query_involving_edges": total,
                    "positive_candidates": int(pos.sum()), "possible_positives": int(pos_all.sum()),
                    "positive_recall": float(pos.sum()/possible) if possible else None, "branches": {}}
        pose = self.images.orientation.to_numpy()
        top, side = pose == "top", np.isin(pose, ("left", "right"))
        cross = lambda x, y: (top[x] & side[y]) | (side[x] & top[y])
        coverage["top_side_positives"] = {"inside": int((pos & cross(a, b)).sum()),
                                         "total": int((pos_all & cross(ia, ib)).sum())}
        plan = keys(candidates)
        for source, old in zip(sources, prior):
            choice, _, stats, _ = source
            available = len(plan & keys(stats))
            historic = len(plan & keys(old[2]))
            if available != len(plan):
                raise ValueError(f"Incomplete local evidence for {choice['method']}: {available}/{len(plan)}")
            coverage["branches"][choice["method"]] = {
                "computed": available, "historic": historic, "fraction": 1.0,
                "prior_fraction": historic / len(plan),
            }
        return coverage

    def labels(self, dense, strategy, threshold, prepared=None):
        if strategy.startswith("independent_"):
            return independent_anchors(dense, self.gallery, self.truth[self.gallery],
                                       strategy.removeprefix("independent_"), threshold)
        anchored, linked = prepared if prepared is not None else (identity_evaluation.anchor_references(dense, self.problem), None)
        groups = identity_evaluation.cluster_predictions(anchored, strategy, threshold, linked)
        labels = identity_evaluation.anchored_labels(groups, self.problem, anchored)[self.query]
        ambiguous = sum(len(np.unique(self.truth[self.gallery & (groups == group)])) > 1
                        for group in np.unique(groups[self.gallery]))
        return labels, {"clusters_with_multiple_gallery_ids": int(ambiguous)}

    def run(self, dense, strategies, thresholds):
        graph = identity_evaluation.anchor_references(dense, self.problem)
        prepared = (linkage(squareform(np.clip(1 - graph, 0, 1), checks=False), method="average")
                    if "average" in strategies and len(graph) > 1 else None)
        trials = []
        for strategy in strategies:
            for threshold in thresholds:
                labels, anchor = self.labels(dense, strategy, threshold, (graph, prepared))
                metrics = self.metrics(labels)
                trials.append({"method": strategy, "threshold": threshold, "metrics": metrics, "anchors": anchor})
        return trials

    def metrics(self, labels):
        return {name: cluster_pair_metrics(self.truth[self.query][mask], labels[mask])
                for name, mask in self.groups.items()}

    def details(self, dense, threshold, species):
        cut = dense[np.ix_(self.query, self.query)]
        qg = dense[np.ix_(self.query, self.gallery)]
        qg_truth = self.truth[self.query, None] == self.truth[self.gallery][None]
        results = {"query_query": sample_metrics(self.positive, cut[self.a, self.b], threshold),
                "query_gallery": sample_metrics(qg_truth.ravel(), qg.ravel(), threshold),
                "retrieval": retrieval(dense, self.images, species, 50)}
        pose = self.images.orientation.to_numpy()[self.query]
        if species in (SALAMANDER, LYNX):
            if species == SALAMANDER:
                one, other = pose == "top", np.isin(pose, ("left", "right"))
            else:
                one, other = pose == "left", pose == "right"
            cross = (one[self.a] & other[self.b]) | (one[self.b] & other[self.a])
            results["cross_view_query_query"] = sample_metrics(
                self.positive[cross], cut[self.a[cross], self.b[cross]], threshold,
            )
        return results


def aggregate(trial):
    return trial["metrics"]["mixed_query"]


def merit(trial):
    metrics = aggregate(trial)
    return (metrics["ari"], -metrics["false_merge_pairs"], -metrics["false_split_pairs"], trial["threshold"])


def guard(trial, baseline, species, rule, stage):
    score, old = aggregate(trial), aggregate(baseline)
    extra = max(int(np.ceil(old["false_merge_pairs"] * rule["max_relative_extra_false_merges"])),
                int(np.ceil(old["positive_pairs"] * rule["max_false_merge_fraction_of_positive_pairs"][species])))
    precision = score["pair_precision"] or 0.
    old_precision = old["pair_precision"] or 0.
    def acceptable(scope):
        before = baseline["metrics"][scope]["ari"]
        after = trial["metrics"][scope]["ari"]
        return before is None or after is None or after >= before - rule["max_subgroup_ari_loss"]
    return (score["ari"] >= old["ari"] + rule[f"minimum_{stage}_gain"] - 1e-12
            and score["false_merge_pairs"] <= old["false_merge_pairs"] + extra
            and precision >= old_precision - rule["max_pair_precision_drop"][species]
            and acceptable("known_query") and acceptable("unknown_query"))


def lynx_reference_comparison(fit, mega):
    # Same held-as-query Fit rows for both reference caps. This diagnostic never changes Calib roles.
    eligible = fit.groupby("identity").filter(lambda rows: len(rows) >= 4)
    per_id = eligible.sort_values(["date", "image_index"]).groupby("identity")
    query = per_id.tail(1).index
    refs = eligible.loc[~eligible.index.isin(query)].sort_values(["date", "image_index"])
    rankings = {}
    for limit in (2, 6):
        selected = query.union(refs.groupby("identity").head(limit).index)
        rows = fit.loc[selected].sort_values("image_index").copy()
        rows["role"] = np.where(rows.index.isin(query), "query", "gallery")
        rows["known"] = True
        positions = fit.index.get_indexer(rows.index)
        rankings[str(limit)] = {"gallery_images": int(rows.role.eq("gallery").sum()),
                                **retrieval(mega[np.ix_(positions, positions)], rows, LYNX, 50)}
    return {"scope": "fit_only_fixed_queries", "identities": len(query), "ranks": rankings}


def score_models(destination, species, config, spec, images, cached_fit_pairs, matrices,
                 sources, prior, choices, graph, proof):
    path = destination / "models" / species
    path.mkdir(parents=True, exist_ok=True)
    fit, cal = images["fit"], images["calib"]
    selection = ClusterEvaluation(cal)
    original = {choice["method"]: table for choice, _, table, _ in prior}
    complete = {choice["method"]: table for choice, _, table, _ in sources}
    classifier_config = load_json(ROOT / "configs/pair_scoring_benchmark.json")
    candidates_path = destination / "candidates" / species / "calib"
    graph_settings = spec["graph_methods"]
    historical_threshold = graph["threshold"]
    fit_blend = load_plan(destination, species, "fit", f"blend_{config['fit_neighbors']:02d}")
    fit_samples = model_pairs(fit, fit_blend, cached_fit_pairs, spec["fit_random_outside_candidate_ratio"],
                             config["seed"])
    fit_cos = matrices["fit"]["DINOv2"]
    historical = recipe(choices, graph, fit, fit_samples, fit_blend, original, fit_cos,
                        historical=True, spec=spec)
    refit_sparse = recipe(choices, graph, fit, fit_samples, fit_blend, original, fit_cos,
                          historical=False, spec=spec)
    refit_full = recipe(choices, graph, fit, fit_samples, fit_blend, complete, fit_cos,
                        historical=False, spec=spec)
    models = {"baseline_historical": historical, "baseline_historical_full": historical,
              "baseline_refit_sparse": refit_sparse, "baseline_refit_calib_complete": refit_sparse,
              "baseline_refit_full": refit_full}
    if species in (LYNX, TURTLE):
        descriptors = {"mega_l": {"Mega-L": 1.}}
        if species == LYNX:
            descriptors["dino_mega_l"] = {"DINOv2": .5, "Mega-L": .5}
        a, b = coords(fit, fit_samples)
        for name, encoders in descriptors.items():
            models[name + "_raw"] = {"type": "fixed", "globals": encoders, "global_weight": 1.,
                                     "global_calibrator": {"calibrator": "cosine"}, "locals": []}
            fit_value = sum(matrices["fit"][key][a, b] * weight for key, weight in encoders.items())
            calibration = fitted_calibrator(fit_samples.assign(cosine=fit_value), "dino", "logistic",
                                            min_slope=spec["mono_slope_floor"])
            models[name + "_monotonic"] = {**models[name + "_raw"], "global_calibrator": calibration}
        if species == LYNX:
            models["mega_l_ali"] = {**refit_full, "globals": {"Mega-L": 1.},
                                    "global_calibrator": models["mega_l_monotonic"]["global_calibrator"]}

    trained = [("lgbm", "lightgbm", spec["pair_backbone_columns"][species], fit_samples, sources)]
    if species == LYNX:
        trained.append(("multi_logistic", "logistic", spec["pair_backbone_columns"][species], fit_samples, sources))
    if species == SALAMANDER:
        trained.append(("local_lgbm", "lightgbm", [], fit_samples, sources))
        for method in ("aliked", "disk"):
            only = [value for value in sources if value[0]["method"] == method]
            trained.append((f"{method}_lgbm", "lightgbm", [], fit_samples, only))
    if species == TURTLE:
        fit_dino = load_plan(destination, species, "fit", f"dino_{config['fit_neighbors']:02d}")
        clean_pairs = model_pairs(fit, fit_dino, cached_fit_pairs[KEYS].assign(pair_sample=""),
                                 spec["fit_random_outside_candidate_ratio"], config["seed"])
        trained.append(("no_mega_lgbm", "lightgbm", ["DINOv2"], clean_pairs, sources))

    for name, kind, backbones, training, method_sources in trained:
        source = {key: matrices["fit"][key] for key in backbones}
        models[name] = fit_pair_model(kind, training, fit, source, method_sources, path / f"{name}.txt", classifier_config)
    store_json(path / "scoring_models.json", models)
    coverage = {}
    fit_coverage = ClusterEvaluation(fit).coverage(fit_blend, sources, prior)
    fixed_trials = {}
    tuned = {}
    candidate_outcomes = []
    refit_trials = []
    for file in sorted(candidates_path.glob("*.csv")):
        name = file.stem
        candidates = load_plan(destination, species, "calib", name)
        coverage[name] = selection.coverage(candidates, sources, prior)
        fixed_trials[name] = {}
        tuned[name] = {}
        for label, model in models.items():
            if (label == "no_mega_lgbm") != name.startswith("dino_"):
                if not label.startswith("baseline_"):
                    continue
            evidence = prior if label in ("baseline_historical", "baseline_refit_sparse") else sources
            matrix = dense_score(model, cal, matrices["calib"], candidates, evidence, path)
            legacy = selection.run(matrix, [graph["clustering"]], [historical_threshold])[0]
            fixed_trials[name][label] = {**legacy, "details": selection.details(matrix, historical_threshold, species)}
            if label.startswith("baseline_") and label != "baseline_refit_full":
                continue
            grid = (spec["raw_similarity_thresholds"] if label.endswith("_raw") else
                    spec["probability_thresholds"])
            trials = selection.run(matrix, graph_settings, grid)
            best = max(trials, key=merit)
            best.update(selection.details(matrix, best["threshold"], species))
            tuned[name][label] = {"best": best, "trials": trials}
            if name == "all":
                continue
            for item in trials:
                tagged = {**item, "candidate_plan": name, "scoring_model": label}
                if label == "baseline_refit_full" and not name.startswith("dino_"):
                    refit_trials.append(tagged)
                elif label != "baseline_refit_full":
                    candidate_outcomes.append(tagged)
        print(f"{species} {name}: {len(candidates)} edges, 100% match coverage, "
              f"models {list(tuned[name])}", flush=True)
    reference = max(refit_trials, key=merit)
    valid = [trial for trial in candidate_outcomes if guard(trial, reference, species, config["selection"], "calib")]
    chosen = max(valid, key=merit) if valid else reference
    print(f"{species}: reference {merit(reference)[0]:.5f}, candidate {merit(chosen)[0]:.5f} "
          f"{chosen['scoring_model']}/{chosen['candidate_plan']}/{chosen['method']}", flush=True)
    diagnostics = lynx_reference_comparison(fit, matrices["fit"]["Mega-L"]) if species == LYNX else None
    return {"coverage": coverage, "inherited_threshold": fixed_trials, "tuned": tuned,
            "fit_blend_coverage": fit_coverage,
            "fit_reference_diagnostic": diagnostics,
            "fit_only_baseline": reference, "calib_candidate": chosen,
            "advances_to_confirm": bool(valid), "input_local_manifest": proof,
            "cohorts": {part: {"images": len(table), "identities": int(table.identity.nunique()),
                               "query": int(table.role.eq("query").sum()), "gallery": int(table.role.eq("gallery").sum())}
                        for part, table in images.items()}}


def run(project):
    start = perf_counter()
    folder = artifact_dir(project, "release_evaluation")
    if (folder / "frozen_config.json").exists():
        raise ValueError("The Calib run is frozen and must remain available for Confirm")
    config, dev, audit, baseline_config, cache, arrays, _ = setup(project)
    spec = load_json(SCORE_CONFIG)
    evidence_file = folder / "evidence_completed.json"
    coverage = load_json(evidence_file)
    if coverage["work_plan_sha256"] != sha256_file(folder / "work_plan.json"):
        raise ValueError("Full local evidence does not match the development plan")
    plan = load_json(folder / "work_plan.json")
    if plan["config_sha256"] != sha256_file(CONFIG) or plan["confirm_scored"]:
        raise ValueError("Development configuration or Confirm seal changed")
    reports = {}
    for species in SPECIES:
        sub = {}
        with_pairs = {}
        for part in ("fit", "calib"):
            sub[part], with_pairs[part], _ = round1_cohort(project, dev, species, part)
        matrices = {part: similarities(arrays, cohort) for part, cohort in sub.items()}
        for part, rows in sub.items():
            public = rows[["image_index", "orientation", "role", "identity"]].copy()
            public.loc[public.role.ne("gallery"), "identity"] = ""
            regenerated = make_candidates(public, matrices[part], species, part, config)
            directory = folder / "candidates" / species / part
            if {file.stem for file in directory.glob("*.csv")} != regenerated.keys():
                raise ValueError(f"Unexpected candidate budgets: {species}/{part}")
            for name, intended in regenerated.items():
                if not intended.equals(load_plan(folder, species, part, name)):
                    raise ValueError(f"Candidate plan changed: {species}/{part}/{name}")
        _, choices = cache.baseline_choices(species)
        graph = baseline_config["species"][species]["graph_case"]
        raw = preexisting_sources(cache, project, species, choices, graph)
        pairs = list(complete_tables(folder, species, raw, coverage))
        complete, prior = zip(*pairs)
        proof = {choice["method"]: coverage["sources"][f"{species}/{choice['method']}"]["completed_sha256"]
                 for choice, _, _, _ in complete}
        reports[species] = score_models(folder, species, config, spec, sub, with_pairs["fit"], matrices,
                                        complete, prior, choices, graph, proof)
        store_json(folder / "calib" / f"{species}.json", reports[species])
    store_json(folder / "calib_summary.json", {
        "species": {name: {k: value[k] for k in ("cohorts", "coverage", "fit_only_baseline",
                                                 "calib_candidate", "advances_to_confirm")}
                    for name, value in reports.items()},
        "reported_on": "calib", "confirm_scored": False,
        "seed": audit["seed"], "evidence_sha256": sha256_file(evidence_file),
        "scoring_config_sha256": sha256_file(SCORE_CONFIG), "wall_seconds": perf_counter() - start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    run(parser.parse_args().project.resolve())
