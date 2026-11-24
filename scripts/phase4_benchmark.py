"""Run frozen-cache Phase 4 comparisons, Holdout and official inference."""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import pandas as pd

import phase2_eval as phase2
from phase2_features import load_json, sha256_file, store_json
from phase3_benchmark import Phase2Cache, environment
from phase3_graph import ari, evaluate_graph
from phase4_candidates import (
    LYNX, SALAMANDER, TURTLE, accepts, augmented_graph, extension,
)
from phase4_lynx import lynx_calibrate, lynx_holdout


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger("phase4")


class Run:
    def __init__(self, project, target, options):
        self.project = project
        self.target = target
        self.options = options
        self.phase3 = project / "artifacts" / "phase3" / "official_only_v1"
        self.parent_file = self.phase3 / "frozen_config.json"
        self.parent = load_json(self.parent_file)
        self.checkpoints = project / "checkpoints" / "lightglue"
        self.cache = Phase2Cache(project / "artifacts" / "phase2", self.parent["options"])
        if options["miewid"] != "disabled" or options["precision"] != "fp32" or options["seed"] != self.parent["seed"]:
            raise ValueError("Phase 4 needs the frozen Phase 3 seed, FP32 and disabled MiewID")
        for species, config in self.parent["species"].items():
            if config["recommended_case"]["k"] is not None:
                raise ValueError(f"Unexpected Mutual KNN parent configuration for {species}")

    def case(self, species):
        return self.parent["species"][species]["recommended_case"]

    def frozen(self):
        value = load_json(self.target / "frozen_config.json")
        if value["config"] != self.options or value["phase3_frozen_sha256"] != sha256_file(self.parent_file):
            raise ValueError("Frozen Phase 4 configuration or Phase 3 base has changed")
        if any(sha256_file(self.cache.root / path) != sha for path, sha in value["calib_inputs"].items()):
            raise ValueError("A Phase 4 Calib input changed after selection")
        return value


def expand(run, species, part, choices, method_tag):
    cache = run.cache
    case = run.case(species)
    images, pairs = cache.split(species, part)
    edges = extension(images, pairs, cache.unit, species, run.options)
    directory = run.target / "pair_benchmark" / part / species / method_tag
    directory.mkdir(parents=True, exist_ok=True)
    edges.to_csv(directory / "new_graph_pairs.csv", index=False)
    LOGGER.info("%s %s %s has %d additional graph candidates", part, species, method_tag, len(edges))
    original, expanded, predictions, resources = augmented_graph(
        cache, species, images, pairs, choices, case, edges, directory, run.checkpoints,
    )
    LOGGER.info("%s %s %s ARI %.5f → %.5f, matches=%s", part, species, method_tag,
                ari(original), ari(expanded), [(r["method"], r["match"]["completed"] if r["match"] else 0)
                                                for r in resources])
    return original, expanded, (images, predictions), resources


def disk_comparator(run, choices):
    cache = run.cache
    case = run.case(SALAMANDER)
    matched = dict(choices[case["model"]])
    matched["method"] = "disk"
    _, fit_pairs = cache.split(SALAMANDER, "fit")
    source = cache.matches(SALAMANDER, matched["variant"], "disk")
    fit = phase2.attach_statistics(fit_pairs, source[source.cap.eq(matched["keypoint_cap"])])
    if fit is None:
        raise ValueError("Missing Fit stats for the fixed-parameter DISK control")
    _, params = phase2.fit_calibration(fit, matched["geometry"], matched["calibrator"])
    matched["parameters"] = params
    return {**choices, case["model"]: matched}


def calibrate(run):
    start = perf_counter()
    cache = run.cache
    results = {}
    frozen = {}
    for species in (SALAMANDER, TURTLE):
        _, choices = cache.baseline_choices(species)
        original, updated, _, resources = expand(run, species, "calib", choices, "phase3_components")
        prior = run.parent["species"][species]["calib_recommended_ari"]
        if abs(ari(original) - prior) > 1e-12:
            raise ValueError(f"Frozen Phase 3 Calib baseline differs for {species}")
        accepted, guards = accepts(original, updated, run.options["acceptance"], recall=species == TURTLE)
        an = {"original": original, "extended": updated, "resources": resources, "accepted": accepted, "guards": guards}
        if species == SALAMANDER:
            disk = disk_comparator(run, choices)
            a, b, _, disk_resources = expand(run, species, "calib", disk, "disk_control")
            an["disk_control"] = {"original": a, "extended": b, "resources": disk_resources,
                                 "fit_parameters": disk[run.case(species)["model"]]["parameters"]}
        results[species] = an
        frozen[species] = {"extend_candidates": accepted, "graph_case": run.case(species)}
    LOGGER.info("Calib A/B complete; beginning Lynx view normalization")
    lynx, lynx_config = lynx_calibrate(cache, run.phase3, run.parent, run.options["lynx"])
    results[LYNX] = lynx
    frozen[LYNX] = {"extend_candidates": False, "graph_case": run.case(LYNX), "rerank": lynx_config}
    store_json(run.target / "calib.json", {"species": results, "wall_seconds": perf_counter() - start})
    store_json(run.target / "frozen_config.json", {
        "config": run.options, "phase3_frozen_sha256": sha256_file(run.parent_file), "species": frozen,
        "selection_partition": "calib", "calib_inputs": cache.digests,
    })


def holdout(run):
    start = perf_counter()
    cache = run.cache
    frozen = run.frozen()
    historical = load_json(run.phase3 / "holdout_metrics.json")
    results, queries = {}, []
    for species, setting in frozen["species"].items():
        _, choices = cache.baseline_choices(species)
        if setting["extend_candidates"]:
            original, selected, (images, prediction), resources = expand(
                run, species, "holdout", choices, "phase3_components",
            )
        else:
            images, pairs = cache.split(species, "holdout")
            problem = phase2.world(images, pairs, cache.unit)
            case = run.case(species)
            evidence = cache.evidence(species, case["model"], choices, problem, pairs)
            original, prediction = evaluate_graph(images, pairs, problem, evidence, case)
            selected, resources = original, []
        previous = historical["species"][species]["recommended"]
        if original["scores"] != previous["scores"]:
            raise ValueError(f"Phase 3 Holdout scores did not replay for {species}")
        results[species] = {"phase3": original, "selected": selected, "new_matches": resources}
        frame = images[["image_id", "dataset", "role", "known"]].copy()
        frame["predicted_identity"] = prediction
        queries.append(frame[frame.role.eq("query")].drop(columns="role"))
        LOGGER.info("%s frozen Holdout ARI %.5f → %.5f", species, ari(original), ari(selected))
    rerank = lynx_holdout(cache, run.phase3, run.parent, frozen["species"][LYNX]["rerank"])
    pd.concat(queries, ignore_index=True).to_csv(run.target / "holdout_queries.csv", index=False)
    store_json(run.target / "holdout.json", {
        "species": results, "lynx_top50": rerank, "wall_seconds": perf_counter() - start,
        "frozen_sha256": sha256_file(run.target / "frozen_config.json"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Directory with existing Phase 2 and 3 artifacts")
    parser.add_argument("--run", default="official_only_v1", help="Subdirectory under artifacts/phase4")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/phase4/official_only.json")
    parser.add_argument("--stage", required=True, choices=("calib", "holdout", "inference", "report"))
    parser.add_argument("--gpus", nargs="+", default=["0"], help="Pascal CUDA devices for official inference")
    args = parser.parse_args()
    if not args.run or args.run in (".", "..") or Path(args.run).name != args.run:
        parser.error("--run must be a simple directory name")
    project = args.project.resolve()
    target = project / "artifacts" / "phase4" / args.run
    if not target.resolve().is_relative_to(project / "artifacts" / "phase4"):
        parser.error("The run directory must be located inside artifacts/phase4")
    target.mkdir(parents=True, exist_ok=True)
    outputs = {"calib": "frozen_config.json", "holdout": "holdout.json",
               "inference": "inference/summary.json", "report": "phase4_report.md"}
    if (target / outputs[args.stage]).exists():
        parser.error("Use a new run directory to repeat a completed stage")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(target / "phase4.log")])
    run = Run(project, target, load_json(args.config))
    config_file = target / "environment.json"
    if not config_file.exists():
        store_json(config_file, environment())
    LOGGER.info("Phase 4 %s", args.stage)
    try:
        if args.stage == "calib":
            calibrate(run)
        elif args.stage == "holdout":
            holdout(run)
        elif args.stage == "inference":
            from phase4_inference import inference
            inference(run, args.gpus)
        else:
            from phase4_report import report
            report(run)
    except Exception:
        LOGGER.exception("Phase 4 failed during %s", args.stage)
        raise


if __name__ == "__main__":
    main()
