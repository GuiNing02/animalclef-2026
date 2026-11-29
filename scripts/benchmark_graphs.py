"""Replay baseline predictions and evaluate graph ablations from cached evidence."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import logging
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit

import identity_evaluation
from graph_ablation import ari, evaluate_graph, passes_guard
from artifact_layout import artifact_file, artifact_names
from global_embeddings import load_json, sha256_file, store_json


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)
METHODS = ("dinov2", "aliked", "disk", "superpoint-open")


def replay_calibrator(run, pairs=None, dense=None):
    """Apply the saved Fit parameters without refitting or reading Query labels."""
    mode = run["calibrator"]
    if mode == "cosine":
        return identity_evaluation.cosine_probability(pairs, dense)
    fit = run["parameters"]
    params = fit["parameters"]
    if dense is None:
        columns, scalar = identity_evaluation.feature_vector(pairs, fit["geometry"])
    else:
        scalar = dense.ravel()
        columns = scalar[:, None]
    if mode == "logistic":
        standardized = (columns - params["center"]) / params["scale"]
        return expit(standardized @ params["coef"] + params["intercept"])
    if mode == "isotonic":
        return np.interp(scalar, params["x"], params["y"])
    raise ValueError(f"Unsupported saved calibrator: {mode}")


@dataclass
class Evidence:
    matrix: np.ndarray
    pair_scores: np.ndarray


class BenchmarkCache:
    def __init__(self, root, options):
        self.root = root.resolve()
        self.options = options
        self.scope = options["name"]
        self.digests = {}
        self.tables = {}
        dino = Path("dinov2", self.scope)
        self.rows = self.csv(dino / "rows.csv")
        audit = self.csv(Path("dataset_audit", self.scope, "images.csv"))
        if (not self.rows.equals(audit[list(self.rows)]) or self.rows.image_id.duplicated().any()
                or not np.array_equal(self.rows.image_index, np.arange(len(self.rows)))):
            raise ValueError("DINO row map and dataset audit disagree")
        self.audit = audit.set_index("image_index")
        self.dino_metadata = load_json(self.track(dino / "summary.json"))
        unit_path = self.track(dino / "embeddings_l2.npy")
        self.unit = np.load(unit_path, mmap_mode="r", allow_pickle=False)
        expected_shape = (len(self.rows), self.dino_metadata["embedding_dim"])
        if self.unit.shape != expected_shape or not np.allclose(np.linalg.norm(self.unit, axis=1), 1, atol=1e-5):
            raise ValueError("DINO normalized embedding shape or row norms are invalid")
        split_summary = Path("splits", self.scope, "summary.json")
        self.split_groups = load_json(self.track(split_summary))["groups"]

    def track(self, relative):
        key = str(relative)
        path = self.root / relative
        if key not in self.digests:
            self.digests[key] = sha256_file(path)
        return path

    def csv(self, relative, **kwargs):
        return pd.read_csv(self.track(relative), keep_default_na=False, **kwargs)

    def metrics_root(self, species):
        suite = self.options["species"][species]["suite"]
        return Path("clustering", self.scope, suite, f"seed_{self.options['seed']}", species)

    def baseline_choices(self, species):
        saved = load_json(self.track(self.metrics_root(species) / "metrics.json"))
        # The historical metrics file stores Fit parameters and Calib choices together
        # with Holdout outcomes. No Holdout outcomes are returned to the selector.
        choices = {
            key: {k: v for k, v in run.items() if k in {
                "method", "variant", "geometry", "calibrator", "keypoint_cap", "global_weight",
                "parameters", "weights", "component_runs", "clustering", "threshold", "calibration_ari",
            }}
            for key, run in saved["runs"].items()
        }
        return saved["selected_by_threshold_validation"], choices

    def split(self, species, part):
        seed = self.options["seed"]
        directory = Path("splits", self.scope, f"seed_{seed}", species, part)
        images = self.csv(directory / "images.csv")
        pairs = self.csv(directory / "pairs.csv")
        summary = self.split_groups[f"{seed}/{species}/{part}"]
        indexed = self.audit.loc[images.image_index]
        if (not images.image_index.is_unique or not images.partition.eq(part).all()
                or not images.dataset.eq(species).all() or not images.split.eq("train").all()
                or not np.array_equal(indexed[["image_id", "identity", "path"]].to_numpy(),
                                      images[["image_id", "identity", "path"]].to_numpy())
                or images.identity.nunique() != summary["identities"]
                or len(images) != summary["images"]):
            raise ValueError(f"Unexpected image rows for {species}/{part}")
        query = images.role.eq("query")
        gallery = images.role.eq("gallery")
        if part == "fit":
            valid_roles = images.role.eq("fit").all() and images.fit_allowed.all() and not images.known.any()
        else:
            expected_known = images.loc[query, "identity"].isin(images.loc[gallery, "identity"])
            valid_roles = (query | gallery).all() and images.loc[query, "known"].equals(expected_known)
        if not valid_roles:
            raise ValueError(f"Inconsistent gallery/query roles for {species}/{part}")
        if (not pairs.a.lt(pairs.b).all() or pairs.duplicated(["a", "b"]).any()
                or not set(pairs.a).union(pairs.b) <= set(images.image_index)):
            raise ValueError(f"Invalid pair keys for {species}/{part}")
        identities = images.set_index("image_index").identity
        if not pairs.same_id.equals(pairs.a.map(identities).eq(pairs.b.map(identities))):
            raise ValueError(f"Inconsistent pair labels for {species}/{part}")
        return images, pairs

    def rankings(self, species, part):
        return self.csv(Path("splits", self.scope, f"seed_{self.options['seed']}",
                             species, part, "retrieval_top50.csv"))

    def matches(self, species, variant, method):
        key = (species, variant, method)
        if key not in self.tables:
            directory = Path("pair_benchmark", self.scope, *key)
            shards = sorted((self.root / directory).glob("part_*.csv.gz"))
            if not shards:
                raise FileNotFoundError(f"No match shards at {self.root / directory}")
            tables = []
            for shard in shards:
                table = pd.read_csv(self.track(shard.relative_to(self.root)))
                sidecar = load_json(self.track(shard.with_suffix(".json").relative_to(self.root)))
                if (len(table) != sidecar["completed"]
                        or sorted(table.cap.unique()) != sorted(sidecar["keypoint_caps"])):
                    raise ValueError(f"Match shard disagrees with its manifest: {shard}")
                tables.append(table)
            combined = pd.concat(tables, ignore_index=True)
            if not combined.a.lt(combined.b).all() or combined.duplicated(["a", "b", "cap"]).any():
                raise ValueError(f"Invalid or overlapping match shards: {key}")
            self.tables[key] = combined
        return self.tables[key]

    def evidence(self, species, name, choices, problem, pairs):
        dino = choices["dinov2"]
        dense = problem["cosine"]
        global_matrix = replay_calibrator(dino, dense=dense).reshape(dense.shape)
        global_scores = replay_calibrator(dino, pairs)
        if name == "dinov2":
            return Evidence(global_matrix, global_scores)
        run = choices[name]
        if "component_runs" in run:
            weights = run["weights"]
            local = [(choices[method], weights[method]) for method in run["component_runs"]]
            global_weight = weights["dinov2"]
        else:
            global_weight = run["global_weight"]
            local = [(run, 1 - global_weight)]
        matrix = global_weight * global_matrix
        scores = global_weight * global_scores
        for choice, weight in local:
            stats = self.matches(species, choice["variant"], choice["method"])
            features = identity_evaluation.attach_statistics(pairs, stats[stats.cap.eq(choice["keypoint_cap"])])
            if features is None or not features[["a", "b"]].equals(pairs[["a", "b"]]):
                raise ValueError(f"Incomplete or reordered match stats for {species}/{name}")
            probability = replay_calibrator(choice, features)
            if not np.isfinite(probability).all():
                raise ValueError(f"Non-finite match probabilities for {species}/{name}")
            matrix = matrix + weight * identity_evaluation.local_matrix(problem, probability)
            scores = scores + weight * probability
        return Evidence(matrix, scores)


def verify_split_roles(cache, species):
    splits = {part: cache.split(species, part) for part in ("fit", "calib", "holdout")}
    pairs_of_roles = [("fit", "calib"), ("fit", "holdout"), ("calib", "holdout")]
    for left, right in pairs_of_roles:
        a, b = splits[left][0], splits[right][0]
        for key in ("identity", "duplicate_group"):
            if set(a[key]) & set(b[key]):
                raise ValueError(f"{key} crosses {left}/{right} for {species}")
        if set(cache.audit.loc[a.image_index, "sha256"]) & set(cache.audit.loc[b.image_index, "sha256"]):
            raise ValueError(f"Exact duplicates cross {left}/{right} for {species}")
    return splits


def baseline(cache, target):
    """Verify historical predictions using frozen choices and no identity benchmark writers."""
    started = perf_counter()
    proof = {}
    for species, config in cache.options["species"].items():
        selected, choices = cache.baseline_choices(species)
        splits = verify_split_roles(cache, species)
        directory = cache.metrics_root(species)
        historical = load_json(cache.track(directory / "metrics.json"))["runs"]
        labels = cache.csv(directory / "outer_queries_and_gallery.csv")
        comparisons = list(dict.fromkeys([*METHODS, selected, *config["comparisons"]]))
        proof[species] = {"benchmark_selected": selected, "runs": {}}
        for part in ("calib", "holdout"):
            images, pairs = splits[part]
            problem = identity_evaluation.world(images, pairs, cache.unit)
            if part == "holdout" and not labels.image_index.equals(images.image_index):
                raise ValueError(f"Historical prediction rows differ for {species}")
            for name in comparisons:
                choice = choices[name]
                evidence = cache.evidence(species, name, choices, problem, pairs)
                scores, pred = identity_evaluation.predict_outer(evidence.matrix, problem, choice)
                item = proof[species]["runs"].setdefault(name, {"choice": choice})
                if part == "holdout":
                    is_query = problem["query"]
                    if scores != historical[name]["scores"] or not np.array_equal(
                            pred[is_query], labels.loc[is_query, name].to_numpy()):
                        raise ValueError(f"Baseline Holdout replay failed for {species}/{name}")
                    item["holdout"] = scores
                else:
                    if abs(scores["mixed_query"]["ari"] - choice["calibration_ari"]) > 1e-12:
                        raise ValueError(f"Baseline Calib replay failed for {species}/{name}")
                    item["calib"] = scores
        LOGGER.info("%s replayed %d configurations with identical Holdout predictions", species, len(comparisons))
    store_json(target / "baseline_replay.json", {
        "seed": cache.options["seed"], "species": proof, "historical_predictions_match": True,
        "wall_seconds": perf_counter() - started, "gpu_peak_allocated_mib": 0,
        "inputs": cache.digests,
    })


def graph_case(name, choice, k=None, threshold=None):
    return {
        "model": name, "k": k, "clustering": choice["clustering"],
        "threshold": choice["threshold"] if threshold is None else threshold,
    }


def case_key(case):
    return tuple(case[field] for field in ("model", "k", "clustering", "threshold"))


def prepare_calib(cache, species):
    primary, choices = cache.baseline_choices(species)
    images, pairs = cache.split(species, "calib")
    problem = identity_evaluation.world(images, pairs, cache.unit)
    names = [primary, *cache.options["species"][species]["comparisons"]]
    evidence = {name: cache.evidence(species, name, choices, problem, pairs) for name in names}
    tested = {}

    def evaluate(case):
        key = case_key(case)
        if key not in tested:
            tested[key], _ = evaluate_graph(images, pairs, problem, evidence[case["model"]], case)
        return tested[key]

    control = evaluate(graph_case(primary, choices[primary]))
    if abs(ari(control) - choices[primary]["calibration_ari"]) > 1e-12:
        raise ValueError(f"graph ablation Original case differs from identity benchmark Calib for {species}")
    mutual = [evaluate(graph_case(primary, choices[primary], k=k)) for k in cache.options["mutual_k"]]
    return primary, choices, evaluate, tested, control, mutual


def ranked_cases(cases):
    # Existing iteration order breaks exact ties, preserving the unmodified case first.
    return sorted(cases, key=ari, reverse=True)


def calibration(cache, target, checkpoints=None):
    from retrieval_diagnostics import lynx_calib

    started = perf_counter()
    options = cache.options
    prepared = {species: prepare_calib(cache, species) for species in options["species"]}
    gate_trigger = any(passes_guard(trial, control, options)
                       for _, _, _, _, control, mutual in prepared.values() for trial in mutual)
    LOGGER.info("Fixed-cut Mutual KNN completed for all species, reliability prerequisite met=%s", gate_trigger)
    summary = {}
    frozen = {}
    for species, (primary, choices, evaluate, tested, control, mutual) in prepared.items():
        log = {
            "original": control, "mutual_knn": mutual,
            "reliability_gate": None, "mutual_and_reliability": None,
        }
        LOGGER.info("%s fixed-cut Original=%0.5f; Mutual KNN=%s", species, ari(control),
                    [(row["k"], round(ari(row), 5)) for row in mutual])
        thresholds = options["threshold_offsets"]

        def around(choice):
            base_cut = choice["threshold"]
            return [base_cut, *(round(base_cut + delta, 8) for delta in thresholds
                                if delta and 0 < base_cut + delta < 1)]

        # Test each competing feature with the same three threshold choices and no graph add-on.
        names = list(dict.fromkeys([primary, *options["species"][species]["comparisons"]]))
        original = {
            name: [evaluate(graph_case(name, choices[name], threshold=cut)) for cut in around(choices[name])]
            for name in names
        }
        controls = [row for group in original.values() for row in group]
        passing = []
        decision_log = []

        def consider(candidate_group, comparison, reference, label):
            best = ranked_cases(candidate_group)[0]
            qualifying = [trial for trial in candidate_group
                          if passes_guard(trial, comparison, options)
                          and passes_guard(trial, reference, options)]
            # Require improvement at two tested settings to avoid selecting an isolated result.
            stable = len(qualifying) >= 2
            if stable:
                passing.append(ranked_cases(qualifying)[0])
            decision_log.append({
                "family": label, "reference": case_key(reference),
                "comparison": case_key(comparison), "best": case_key(best),
                "best_ari": ari(best), "qualifying": [case_key(row) for row in qualifying],
                "accepted": stable,
            })

        for name, family in original.items():
            consider(family, control, control, f"original/{name}")
        comparison = ranked_cases(controls)[0]
        mutual_family = [
            evaluate(graph_case(primary, choices[primary], k=k, threshold=cut))
            for k in options["mutual_k"] for cut in around(choices[primary])
        ]
        consider(mutual_family, comparison, control, "mutual_knn")
        selected = ranked_cases(passing)[0] if passing else control
        frozen[species] = {
            "original_case": graph_case(primary, choices[primary]),
            "recommended_case": {field: selected[field] for field in graph_case(primary, choices[primary])},
            "calib_original_ari": ari(control), "calib_recommended_ari": ari(selected),
        }
        summary[species] = {"fixed_cut_ablation": log, "trials": list(tested.values()), "selection": decision_log}
        LOGGER.info("%s recommends %s k=%s cut=%.2f (Calib ARI %.5f -> %.5f)",
                    species, selected["model"], selected["k"], selected["threshold"], ari(control), ari(selected))

    retrieval = lynx_calib(cache, target, checkpoints, replay_calibrator)
    code_inputs = {str(path.relative_to(ROOT)): sha256_file(path) for path in (
        Path(__file__), ROOT / "scripts/graph_ablation.py", ROOT / "scripts/retrieval_diagnostics.py",
        ROOT / "scripts/identity_evaluation.py", ROOT / "scripts/global_embeddings.py",
        ROOT / "scripts/local_matching.py", ROOT / "scripts/check_lightglue.py",
    )}
    store_json(target / "calib_trials.json", {
        "species": summary, "lynx_top50": retrieval, "reliability_trial_enabled": False,
        "reliability_prerequisite_met": gate_trigger,
        "reliability_skip_reason": ("Gate requires a separate trial for this data"
                                    if gate_trigger else "No fixed-cut Mutual KNN trial cleared the Calib guard"),
        "wall_seconds": perf_counter() - started, "gpu_peak_allocated_mib": retrieval["gpu_peak_allocated_mib"],
    })
    store_json(target / "frozen_config.json", {
        "seed": options["seed"], "early_results": "Fit parameters and Calib results only",
        "options": options, "species": frozen, "lynx_top50": retrieval["frozen"],
        "calib_input_sha256": cache.digests, "code_sha256": code_inputs,
        "calib_extra_matches": {
            item["supplemental"]["shard"]: item["supplemental"]["sha256"]
            for item in retrieval["methods"].values() if item["supplemental"] is not None
        },
    })


def holdout(cache, target):
    from retrieval_diagnostics import lynx_holdout

    started = perf_counter()
    frozen = load_json(target / "frozen_config.json")
    if frozen["options"] != cache.options:
        raise ValueError("Run configuration differs from the frozen Calib configuration")
    for file, checksum in frozen["calib_input_sha256"].items():
        cache.track(Path(file))
        if cache.digests[file] != checksum:
            raise ValueError(f"Frozen Calib input changed: {file}")
    for file, checksum in frozen["code_sha256"].items():
        if sha256_file(ROOT / file) != checksum:
            raise ValueError(f"Frozen source changed: {file}")
    for file, checksum in frozen["calib_extra_matches"].items():
        if sha256_file(target / file) != checksum:
            raise ValueError(f"Frozen supplemental pair stats changed: {file}")
    results = {}
    output_labels = []
    for species, settings in frozen["species"].items():
        _, choices = cache.baseline_choices(species)
        images, pairs = cache.split(species, "holdout")
        problem = identity_evaluation.world(images, pairs, cache.unit)
        results[species] = {}
        labels = images[["image_id", "image_index", "known", "identity"]].copy()
        labels["species"] = species
        for family in ("original", "recommended"):
            case = settings[f"{family}_case"]
            evidence = cache.evidence(species, case["model"], choices, problem, pairs)
            result, predictions = evaluate_graph(images, pairs, problem, evidence, case)
            results[species][family] = result
            labels[f"{family}_prediction"] = predictions
        output_labels.append(labels.loc[problem["query"]])
        LOGGER.info("%s final Holdout Original=%.5f; recommended=%.5f", species,
                    ari(results[species]["original"]), ari(results[species]["recommended"]))
    retrieval = lynx_holdout(cache, frozen["lynx_top50"], replay_calibrator)
    pd.concat(output_labels, ignore_index=True).to_csv(target / "holdout_query_predictions.csv", index=False)
    store_json(target / "holdout_metrics.json", {
        "species": results, "lynx_top50": retrieval, "wall_seconds": perf_counter() - started,
        "gpu_peak_allocated_mib": 0, "input_sha256": cache.digests,
        "frozen_config_sha256": sha256_file(target / "frozen_config.json"),
    })


def environment():
    return {
        "python": sys.version.split()[0], "executable": sys.executable,
        "torch": version("torch"), "torchvision": version("torchvision"),
        "numpy": version("numpy"), "scipy": version("scipy"), "scikit-learn": version("scikit-learn"),
    }


def main():
    from retrieval_diagnostics import texas

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/graph_ablation.json")
    parser.add_argument("--baseline-cache", type=Path, required=True, help="Read-only identity benchmark cache")
    parser.add_argument("--output", type=Path, required=True, help="New run directory under artifacts/graph_ablation")
    parser.add_argument("--checkpoints", type=Path, help="Existing LightGlue checkpoint directory for missing Lynx Calib matches")
    proofs = {"baseline": "baseline_replay.json", "calib": "frozen_config.json",
              "holdout": "holdout_metrics.json", "texas": "texas/summary.json", "report": "graph_ablation_report.md"}
    parser.add_argument("--stage", required=True, choices=(*proofs, "all"))
    args = parser.parse_args()
    options = load_json(args.config)
    if (options["miewid"] != "disabled" or options["precision"] != "fp32"
            or options["name"] != "official_only" or options["external_sources"]):
        parser.error("graph ablation currently supports FP32 official-only cached experiments with MiewID disabled")
    target = args.output.resolve()
    source = args.baseline_cache.resolve()
    if (target.is_relative_to(source) or source.is_relative_to(target)
            or not any(path.name in artifact_names("graph_ablation") and path.parent.name == "artifacts"
                       for path in target.parents)):
        parser.error("--output must be a run directory under artifacts/graph_ablation, separate from --baseline-cache")
    stages = tuple(proofs) if args.stage == "all" else (args.stage,)
    for stage in stages:
        if artifact_file(target, proofs[stage]).exists():
            parser.error(f"Stage {stage} already finished in this run directory. Choose a new --output")
    target.mkdir(parents=True, exist_ok=True)
    recorded = target / "effective_config.json"
    if recorded.exists() and load_json(recorded) != options:
        parser.error("Config differs from this run directory's effective configuration")
    if not recorded.exists():
        store_json(recorded, options)
        store_json(target / "environment.json", environment())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(target / "graph_ablation.log")])
    prerequisites = {"calib": ("baseline",), "holdout": ("calib",),
                     "report": ("baseline", "calib", "holdout", "texas")}
    for stage in stages:
        LOGGER.info("Stage=%s identity benchmark=%s output=%s", stage, source, target)
        try:
            for previous in prerequisites.get(stage, ()):
                if not artifact_file(target, proofs[previous]).is_file():
                    raise FileNotFoundError(f"Complete {previous} before {stage}")
            if stage == "report":
                from report_graph_ablation import report

                report(target)
            else:
                cache = BenchmarkCache(source, options)
                if stage == "calib":
                    calibration(cache, target, args.checkpoints.resolve() if args.checkpoints else None)
                else:
                    {"baseline": baseline, "holdout": holdout, "texas": texas}[stage](cache, target)
        except Exception:
            LOGGER.exception("graph ablation stage %s failed", stage)
            raise


if __name__ == "__main__":
    main()
