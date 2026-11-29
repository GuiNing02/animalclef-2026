"""Run one-change Salamander trials and independent Mega vs DINO turtle pipelines."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import identity_evaluation
from dataset_workflow import top_indices
from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json
from benchmark_graphs import BenchmarkCache
from candidate_graph import KEYS, SALAMANDER, TURTLE, components
from benchmark_embeddings import aligned_embeddings, fixed_components, pairs_for_round, similarities
from benchmark_pair_scoring import dense_edges, evaluated, feature_rows, training_pairs
from development_protocol import ROOT, round1_cohort, split_audit


def mixed(result):
    return result["clustering"]["scores"]["mixed_query"]["clustering"]


def cross_hard_negatives(images, matrix, prior, k):
    """DINOv2 nearest top-side negatives, excluding suspected duplicate links."""
    pose = images.orientation.to_numpy()
    top = pose == "top"
    side = np.isin(pose, ("left", "right"))
    cross = (top[:, None] & side[None, :]) | (side[:, None] & top[None, :])
    identity = images.identity.to_numpy()
    component = images.component.to_numpy()
    allowed = cross & (identity[:, None] != identity[None, :]) & (component[:, None] != component[None, :])
    indices = images.image_index.to_numpy()
    dense = np.where(allowed, matrix, -np.inf)
    chosen = set()
    for a, neighbors in enumerate(top_indices(dense, k)):
        for b in neighbors:
            if allowed[a,b]:
                chosen.add(tuple(sorted((int(indices[a]), int(indices[b])))))
    current = set(prior[KEYS].itertuples(index=False, name=None))
    return pd.DataFrame(sorted(chosen - current), columns=KEYS, dtype=np.int64).assign(
        same_id=False, pair_sample="extra_cross_view_hard_negative", graph_candidate=False,
    )


def fit_booster(gbm, train, labels, spec, changes, pos_weight):
    params = {**spec["parameters"], **changes}
    values = labels.to_numpy(dtype=np.int8)
    if len(np.unique(values)) != 2:
        raise ValueError("A LightGBM Fit fold needs both pair labels")
    weights = np.where(values > 0, pos_weight, 1.)
    data = gbm.Dataset(train.to_numpy(), label=values, weight=weights, feature_name=list(train))
    return gbm.train(params, data, num_boost_round=spec["rounds"])


def logit(probability):
    p = np.asarray(probability).clip(1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


def fit_platt(gbm, samples, images, features, spec, changes, weight, folds, seed):
    # Group by existing pHash components. Both pair endpoints must be held to score an OOF row.
    lookup = images.set_index("image_index").component
    groups = np.array(sorted(lookup.unique()))
    rng = np.random.default_rng(seed)
    a = samples.a.map(lookup).to_numpy()
    b = samples.b.map(lookup).to_numpy()
    truth, probability = [], []
    records = []
    for withheld in np.array_split(rng.permutation(groups), folds):
        a_held, b_held = np.isin(a, withheld), np.isin(b, withheld)
        train = ~(a_held | b_held)
        scored = a_held & b_held
        record = {"train_pairs": int(train.sum()), "scored_pairs": int(scored.sum()),
                  "held_components": len(withheld), "scored_positives": int(samples.same_id[scored].sum())}
        records.append(record)
        if not scored.any():
            continue
        model = fit_booster(gbm, features[train], samples.same_id[train], spec, changes, weight)
        probability.extend(model.predict(features[scored].to_numpy(), num_threads=spec["parameters"]["num_threads"]))
        truth.extend(samples.same_id[scored].tolist())
    if len(set(truth)) != 2:
        raise ValueError("Fit OOF calibration has insufficient pair label coverage")
    calibrator = LogisticRegression(max_iter=200).fit(logit(probability), truth)
    return calibrator, {"folds": records, "oof_pairs": len(truth), "slope": float(calibrator.coef_[0][0]),
                        "intercept": float(calibrator.intercept_[0]), "fit_only": True}


def wins(proposed, baseline, guard):
    a, b = mixed(proposed), mixed(baseline)
    return (a["ari"] >= b["ari"] + guard["minimum_calib_ari_gain"] - 1e-12
            and a["false_merge_pairs"] <= b["false_merge_pairs"] + guard["maximum_added_false_merges"]
            and a["false_split_pairs"] < b["false_split_pairs"])


def importance(model):
    gain = model.feature_importance(importance_type="gain")
    total = gain.sum()
    return {name: float(value / total) for name,value in sorted(
        zip(model.feature_name(), gain), key=lambda item: -item[1])} if total else {}


class Study:
    def __init__(self, project, species):
        import lightgbm

        self.gbm = lightgbm
        self.project = project
        self.species = species
        embedding_dir = artifact_dir(project, "embedding_benchmark")
        original = load_json(ROOT / "configs/species_benchmark.json")
        development, self.audit = split_audit(project, original)
        self.options = load_json(ROOT / "configs/embedding_benchmark.json")
        self.source = load_json(ROOT / "configs/pair_scoring_benchmark.json")
        if f"lightgbm=={lightgbm.__version__}" != self.source["package"]:
            raise ValueError("Expected the embedding benchmark isolated LightGBM")
        self.config = load_json(ROOT / "configs/species_pair_scoring.json")
        parent = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
        self.case = parent["species"][species]["recommended_case"]
        cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), parent["options"])
        self.embeddings, self.provenance = aligned_embeddings(project, embedding_dir, cache)
        original_summary = load_json(embedding_dir/"round1/summary.json")
        if self.provenance != original_summary["embedding_sha256"]:
            raise ValueError("Embedding cache changed")
        _, known = cache.baseline_choices(species)
        _, spec = components(known, self.case["model"])
        self.sources = fixed_components(cache, project, species, spec)
        self.images, self.initial_samples, self.hashes = {}, {}, {}
        for part in ("fit","calib"):
            self.images[part], self.initial_samples[part], self.hashes[part] = round1_cohort(project, development, species, part)

    def prepare(self, features, routed=False, comparison_pairs=None):
        arrays = {name: self.embeddings[name] for name in features}
        matrix = {role: similarities(arrays, rows) for role,rows in self.images.items()}
        samples = self.initial_samples
        if routed:
            # Recompute own Top-K and negative pools. The no-Mega route never ranks on Mega.
            source = arrays[features[0]]
            rng = np.random.default_rng(self.config["seed"])
            samples = {
                part: pairs_for_round(rows, matrix[part], source, self.species, self.options, rng)
                for part,rows in self.images.items()
            }
        train = training_pairs(samples["fit"], self.images["fit"], self.sources)
        edges, a,b = dense_edges(self.images["calib"], samples["calib"])
        ev, states, _ = feature_rows(edges, self.images["calib"], matrix["calib"], self.sources, only_graph=True)
        sampled = samples["calib"]
        if comparison_pairs is not None:
            graph = sampled.loc[sampled.graph_candidate, KEYS]
            extra = sampled.loc[sampled.graph_candidate].assign(pair_sample="")
            sampled = pd.concat([comparison_pairs, extra], ignore_index=True).drop_duplicates(KEYS)
            sampled = sampled.drop(columns="graph_candidate").merge(
                graph.assign(graph_candidate=True), on=KEYS, how="left", validate="one_to_one",
            )
            sampled = sampled.assign(graph_candidate=sampled.graph_candidate.eq(True))
        problem = identity_evaluation.world(self.images["calib"], sampled, arrays[features[0]])
        return matrix, train, ev, a,b, sampled, problem, states

    def evaluate(self, score, a,b, sampled, problem):
        return evaluated(score,a,b,self.images["calib"],sampled,problem,self.case,self.species,self.options)

    def fit(self, fit, bank, params, positive_weight):
        x, availability, _ = feature_rows(fit, self.images["fit"], bank["fit"], self.sources, only_graph=False)
        model = fit_booster(self.gbm, x, fit.same_id, self.source, params, positive_weight)
        return model,x,availability

    def predict(self, model, features):
        return model.predict(features.to_numpy(), num_threads=self.source["parameters"]["num_threads"])

    def cohort_summary(self):
        return {
            split: {"images": len(images), "identities": images.identity.nunique(),
                    "gallery": int(images.role.eq("gallery").sum()), "queries": int(images.role.eq("query").sum())}
            for split, images in self.images.items()
        }


def salamander(project, out):
    start = perf_counter()
    study = Study(project, SALAMANDER)
    guard = study.config["salamander"]
    matrix, initial, calib, a,b, sampled, problem, coverage = study.prepare(("DINOv2","Mega-T","Mega-L"))
    extra = cross_hard_negatives(study.images["fit"], matrix["fit"]["DINOv2"], initial, guard["hard_cross_view_k"])
    expanded = pd.concat([initial, extra], ignore_index=True)
    trials, steps = {}, []
    out.mkdir(parents=True, exist_ok=False)

    def run_trial(name, fit, changes, weight):
        model, features, info = study.fit(fit, matrix, changes, weight)
        score = study.predict(model, calib)
        result = study.evaluate(score,a,b,sampled,problem)
        trials[name] = {"evaluation": result, "parameters": changes, "positive_weight": weight,
                        "fit_pairs": len(fit), "fit_positives": int(fit.same_id.sum()),
                        "feature_importance_gain_fraction": importance(model), "fit_evidence": info}
        old = mixed(result)
        print(f"{name:25s} ARI={old['ari']:.5f} precision={old['pair_precision']} "
              f"recall={old['pair_recall']:.5f} false_merge={old['false_merge_pairs']} false_split={old['false_split_pairs']}",
              flush=True)
        return name,fit,changes,weight,model,features,score,result

    def base_or_candidate(current, options, objective):
        valid = [item for item in options if wins(item[-1], current[-1], guard)]
        new = max(valid, key=lambda item:mixed(item[-1])["ari"]) if valid else current
        steps.append({"mechanism": objective, "current": current[0], "tried": [row[0] for row in options], "selected": new[0]})
        return new

    best = run_trial("development_lightgbm", initial, {}, 1.)
    classifier_summary = load_json(artifact_dir(project, "embedding_benchmark") / "pair_round1/classifier_summary.json")
    saved = classifier_summary["species"][SALAMANDER]["scores"]["lightgbm"]
    if mixed(best[-1]) != mixed(saved):
        raise ValueError("embedding benchmark LightGBM baseline did not replay")
    best = base_or_candidate(best, [run_trial("cross_hard_negatives",expanded,{},1.)], "new hard negatives")
    best = base_or_candidate(best, [run_trial(f"positive_weight_{w:g}",best[1],best[2],w)
                                    for w in guard["positive_weights"]], "positive sample weight")
    best = base_or_candidate(best, [run_trial(f"depth_{shape['max_depth']}_leaves_{shape['num_leaves']}",
                                             best[1],shape,best[3])
                                    for shape in guard["tree_shapes"]], "tree capacity")

    name, fit, changes, weight, model, features, score, result = best
    platt, meta = fit_platt(study.gbm, fit, study.images["fit"], features, study.source, changes, weight,
                            guard["platt_fold_count"], study.config["seed"])
    calibrated = study.evaluate(platt.predict_proba(logit(score))[:,1],a,b,sampled,problem)
    use_calibration = meta["slope"] > 0 and wins(calibrated, result, guard)
    chosen = calibrated if use_calibration else result
    print(f"Fit OOF Platt ARI={mixed(calibrated)['ari']:.5f} applied={use_calibration}", flush=True)
    model.save_model(str(out/"selected_calib_booster.txt"))
    fit[KEYS+["same_id","pair_sample"]].to_csv(out/"selected_fit_pairs.csv", index=False)
    store_json(out/"evaluation.json", {
        "reported_on": "calib", "confirm_scored": False, "official_inference": False,
        "classifier_baseline_replayed": True, "tries": trials, "steps": steps,
        "additional_cross_view_hard_negatives": len(extra),
        "selected": name, "selected_calib_score": chosen,
        "calibration": {"fit_oof": meta, "evaluation": calibrated, "accepted": use_calibration},
        "cohorts": study.cohort_summary(), "cohort_sha256": study.hashes, "inputs": study.provenance,
        "calib_missing_evidence": coverage, "booster_sha256": sha256_file(out/"selected_calib_booster.txt"),
        "seconds": perf_counter()-start,
    })


def turtle(project, out):
    start = perf_counter()
    study = Study(project, TURTLE)
    results = {}
    comparison_pairs = None
    out.mkdir(parents=True, exist_ok=False)
    for route, descriptor in (("A_no_mega", "DINOv2"), ("B_mega_only_global", "Mega-L")):
        matrix, train, calib, a,b, sampled, problem, states = study.prepare(
            (descriptor,), routed=True, comparison_pairs=comparison_pairs,
        )
        if comparison_pairs is None:
            comparison_pairs = sampled.loc[sampled.pair_sample.ne("")].copy()
            comparison_pairs.to_csv(out / "calib_reporting_pairs.csv", index=False)
        model, features, train_evidence = study.fit(train, matrix, {}, 1.)
        prob = study.predict(model,calib)
        evaluated = study.evaluate(prob,a,b,sampled,problem)
        model_path = out/(route+".txt")
        model.save_model(str(model_path))
        results[route] = {
            "global_descriptor": descriptor, "input_features": list(features), "fit_pairs": len(train),
            "fit_positives": int(train.same_id.sum()), "fit_pair_types": train.pair_sample.value_counts().to_dict(),
            "fit_local_evidence": train_evidence, "calib_local_evidence": states,
            "calib_graph_candidates": int(sampled.graph_candidate.sum()), "evaluation": evaluated,
            "fit_model_sha256": sha256_file(model_path),
            "pretraining_overlap_note": ("SeaTurtleIDHeads is related; overlap cannot be excluded per image."
                                         if route.startswith("B") else "No MegaDescriptor used in scoring or sampling."),
        }
        train[KEYS+["same_id","pair_sample"]].to_csv(out/(route+"_fit_pairs.csv"),index=False)
        print(route, mixed(evaluated), flush=True)
    store_json(out/"evaluation.json", {
        "reported_on": "calib", "confirm_scored": False, "official_inference": False,
        "policy": "Same images, top-K budgets and DINO-route labeled Calib reporting pairs. Each encoder generates "
                  "its own Fit hard negatives and candidate ranking. Existing local matches only.",
        "cohorts": study.cohort_summary(), "cohort_sha256": study.hashes, "routes": results,
        "seconds": perf_counter()-start,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species", choices=("salamander", "turtle"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", help="New directory name under artifacts/species_benchmark")
    args = parser.parse_args()
    project = args.project.resolve()
    output_root = artifact_dir(project, "species_benchmark")
    task = salamander if args.species=="salamander" else turtle
    if args.run is not None and (Path(args.run).name != args.run or args.run in ("", ".", "..")):
        parser.error("--run must be a directory name")
    task(project, output_root / (args.run or f"{args.species}_pairs_v1"))
