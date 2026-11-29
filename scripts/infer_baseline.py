"""Apply the baseline clustering graph to official queries using descriptor overlays."""

import argparse
import concurrent.futures
import logging
import os
from pathlib import Path
import queue
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np
import pandas as pd

import identity_evaluation
from global_embeddings import config as read_config, load_json, read_dataset, sha256_file, store_json
from local_matching import extract_needed, match_pairs
from benchmark_graphs import replay_calibrator
from candidate_graph import (
    KEYS, LYNX, SALAMANDER, TEXAS, TURTLE, candidate_keys, check_descriptor, components, edge_frame, keys, pair_frame,
)


ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def done_rows(path):
    with h5py.File(path, "r") as cache:
        return cache["done"][:]


def gallery_nodes(images, seen, count):
    """Choose per-identity references, favoring cached descriptors and different observed poses."""
    if count < 1:
        raise ValueError("The official gallery needs a positive image cap")
    train = images[images.split.eq("train") & images.identity.ne("")].copy()
    train["cached"] = seen[train.image_index]
    train = train.sort_values(["cached", "date", "image_index"], ascending=[False, True, True])
    order = []
    for _, group in train.groupby("identity", sort=True):
        unique = group.drop_duplicates("sha256")
        with_pose = unique[~unique.orientation.isin(("", "unknown"))]
        distinct_view = with_pose.drop_duplicates("orientation").index
        # Keep the most reusable image first. Then prefer a cached alternative pose.
        first = unique.iloc[0]
        candidates = unique.iloc[1:].copy()
        candidates["alternate_view"] = (
            candidates.index.isin(distinct_view) & candidates.orientation.ne(first.orientation)
        )
        candidates.sort_values(["cached", "alternate_view", "date", "image_index"],
                               ascending=[False, False, True, True], inplace=True)
        order.extend([int(first.image_index), *candidates.image_index.iloc[:count - 1].astype(int)])
    return set(order)


def official_nodes(cache, species, masks, options):
    images = cache.audit[cache.audit.dataset.eq(species)].reset_index()
    gallery = gallery_nodes(images, np.logical_and.reduce(masks), options["reference_per_identity"])
    queries = images.split.eq("test")
    if not queries.any() or images.loc[queries, "identity"].ne("").any():
        raise ValueError(f"Expected the official unlabeled query cohort for {species}")
    selected = images.loc[queries | images.image_index.isin(gallery)].copy()
    selected["role"] = np.where(selected.split.eq("test"), "query", "gallery")
    # There is no Known/Unknown truth on the official cohort.
    selected["known"] = False
    return selected.sort_values("image_index").reset_index(drop=True)


def official_plan(run, frozen, folder, benchmark_options, *, read_only=False):
    cache = run.cache
    settings = run.options
    plans = {}
    jobs = []
    for species in (LYNX, SALAMANDER, TURTLE):
        _, choices = cache.baseline_choices(species)
        case = frozen["species"][species]["graph_case"]
        _, local = components(choices, case["model"])
        paths = [check_descriptor(cache, species, choice, run.checkpoints) for choice, _ in local]
        masks = [done_rows(path) for path in paths]
        images = official_nodes(cache, species, masks, settings["inference"])
        expand = frozen["species"][species]["extend_candidates"]
        general = settings["turtle_top_k"][int(expand and species == TURTLE)]
        cross = settings["cross_view_top_k"][int(expand)] if species == SALAMANDER else 0
        edges = edge_frame(candidate_keys(images, cache.unit, general=general, cross=cross,
                                          references=settings["gallery_top_k"]))
        nparts = settings["inference"]["match_shards"]
        plans[species] = (images, edges, choices, case, [])
        for (choice, _), source, mask in zip(local, paths, masks):
            method, variant, cap = choice["method"], choice["variant"], choice["keypoint_cap"]
            table = cache.matches(species, variant, method)
            covered = edges.merge(table[table.cap.eq(cap)], on=KEYS, how="left", validate="one_to_one")
            need = covered.loc[covered.matches.isna(), KEYS]
            indices = np.unique(need.to_numpy())
            missing = indices[~mask[indices]]
            directory = folder / "work" / species / method
            if not read_only:
                directory.mkdir(parents=True, exist_ok=True)
            pair_plan = directory / "pair_plan.csv"
            if pair_plan.exists():
                if not need.reset_index(drop=True).equals(pd.read_csv(pair_plan)):
                    raise ValueError(f"Official pair plan changed: {pair_plan}")
            elif read_only:
                raise FileNotFoundError(pair_plan)
            else:
                need.to_csv(pair_plan, index=False)
            manifest = directory / "job.json"
            job = {
                "species": species, "variant": variant, "method": method, "cap": cap,
                "options": benchmark_options, "rows": str(cache.root / "dinov2" / cache.scope / "rows.csv"),
                "descriptor_source": str(source), "checkpoints": str(run.checkpoints),
                "parts": min(nparts, len(need)), "extract_indices": [int(i) for i in missing],
                "match_pairs": len(need), "cached_pairs": len(covered) - len(need),
                "cached_descriptor_images": int(mask[indices].sum()),
                "pair_plan_sha256": sha256_file(pair_plan),
            }
            if manifest.exists() and load_json(manifest) != job:
                raise ValueError(f"Official worker inputs changed: {manifest}")
            if not manifest.exists():
                if read_only:
                    raise FileNotFoundError(manifest)
                store_json(manifest, job)
            jobs.append((manifest, job))
            plans[species][-1].append((manifest, job, covered[covered.matches.notna()].copy()))
        LOGGER.info("Official %s plan: queries=%d gallery=%d local_edges=%d",
                    species, int(images.role.eq("query").sum()), int(images.role.eq("gallery").sum()), len(edges))
    return plans, jobs


def match_path(directory, job, part):
    return directory / f"part_{part:02d}_of_{job['parts']:02d}_kp{job['cap']}.csv.gz"


def worker(job_path, mode, part):
    job = load_json(job_path)
    directory = job_path.parent
    overlay = directory / "new_descriptors.h5"
    checkpoints = Path(job["checkpoints"])
    plan = directory / "pair_plan.csv"
    if sha256_file(plan) != job["pair_plan_sha256"]:
        raise ValueError("Official worker pair plan checksum mismatch")
    if mode == "extract":
        options = job["options"]
        frame = read_dataset(options)
        reference = pd.read_csv(job["rows"], dtype={"image_id": str}, keep_default_na=False)
        if not reference.equals(frame[list(reference)]):
            raise ValueError("Official extraction metadata does not match the existing cache")
        extract_needed(options, frame, job["extract_indices"], job["method"], job["species"], job["variant"],
                       output_path=overlay, checkpoint_root=checkpoints, use_smoke_test_cache=False)
    else:
        frame = pd.read_csv(job["rows"], dtype={"image_id": str}, keep_default_na=False)
        pairs = pd.read_csv(plan)
        target = match_pairs(job["options"], frame, pairs, job["method"], job["species"], job["variant"],
                             part, job["parts"], [job["cap"]], descriptor_cache=Path(job["descriptor_source"]),
                             output_directory=directory, checkpoint_root=checkpoints,
                             overlay_cache=overlay if job["extract_indices"] else None)
        if target != match_path(directory, job, part):
            raise ValueError(f"Unexpected official match shard: {target}")


def schedule(jobs, gpus):
    if not jobs:
        return
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("Use a nonempty list of distinct Pascal GPUs")
    available = queue.Queue()
    for gpu in gpus:
        available.put(gpu)

    def run(task):
        path, kind, part = task
        gpu = available.get()
        log = path.parent / f"{kind}_{part:02d}.log"
        command = [sys.executable, "-Bu", str(Path(__file__).resolve()), str(path), kind, str(part)]
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
        try:
            LOGGER.info("GPU %s %s %s part %d", gpu, kind, path.parent.relative_to(path.parents[3]), part)
            with log.open("a", encoding="utf-8") as output:
                print(f"GPU {gpu} {command!r}", file=output, flush=True)
                subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Official GPU worker failed. See {log}") from error
        finally:
            available.put(gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            future.result()


def official_graph(cache, species, plan):
    images, edges, choices, case, jobs = plan
    pairs = pair_frame(images, edges)
    problem = identity_evaluation.world(images, pairs, cache.unit)
    dense = problem["cosine"]
    global_weight, local = components(choices, case["model"])
    matrix = global_weight * replay_calibrator(choices["dinov2"], dense=dense).reshape(dense.shape).astype(float)
    resources = []
    for (choice, weight), (manifest, job, cached) in zip(local, jobs):
        directory = manifest.parent
        expected = pd.read_csv(directory / "pair_plan.csv")
        sheets = [cached]
        shards = []
        for part in range(job["parts"]):
            path = match_path(directory, job, part)
            stats = pd.read_csv(path)
            if keys(stats) != keys(expected.iloc[part::job["parts"]]) or not stats.cap.eq(choice["keypoint_cap"]).all():
                raise ValueError(f"Incomplete official match shard: {path}")
            sheets.append(stats)
            manifest_data = load_json(path.with_suffix(".json"))
            shards.append({"file": str(path), "sha256": sha256_file(path), **manifest_data})
        scored = pairs.merge(pd.concat(sheets, ignore_index=True), on=KEYS, how="left", validate="one_to_one")
        if len(scored) != len(pairs) or scored.matches.isna().any():
            raise ValueError(f"Missing official pair stats for {species}/{choice['method']}")
        local_matrix = identity_evaluation.local_matrix(problem, replay_calibrator(choice, scored))
        matrix += weight * local_matrix
        overlay = directory / "new_descriptors.json"
        resources.append({
            "method": choice["method"], "new_descriptor_images": len(job["extract_indices"]),
            "cached_descriptor_images": job["cached_descriptor_images"],
            "cached_pairs": job["cached_pairs"], "new_pairs": job["match_pairs"],
            "feature_resources": load_json(overlay) if overlay.exists() else None, "match_shards": shards,
        })
    if not np.isfinite(matrix).all():
        raise ValueError(f"Non-finite official affinity for {species}")
    scores = identity_evaluation.anchor_references(matrix, problem)
    groups = identity_evaluation.cluster_predictions(scores, case["clustering"], case["threshold"])
    return problem, scores, groups, resources


def official_assignments(cache, species, plan, *, graph=None):
    images, edges, _, _, _ = plan
    problem, scores, groups, resources = official_graph(cache, species, plan) if graph is None else graph
    labels = identity_evaluation.anchored_labels(groups, problem, scores)
    query = images.loc[problem["query"], ["image_id", "dataset", "image_index"]].copy()
    query["group"] = labels[problem["query"]]
    gallery = query.group.str.startswith("reference_")
    novel_ids = query.loc[~gallery].groupby("group").image_index.min()
    query["identity_source"] = np.where(gallery, "gallery", "novel_cluster")
    query["predicted_identity"] = query.group.str.removeprefix("reference_")
    query.loc[~gallery, "predicted_identity"] = query.loc[~gallery, "group"].map(novel_ids).map(
        lambda index: f"{species}::novel::{int(index)}"
    )
    sizes = query.predicted_identity.value_counts()
    result = {"queries": len(query), "gallery_images": int(problem["gallery"].sum()),
              "gallery_identities": len(set(problem["identity"][problem["gallery"]])),
              "gallery_assigned": int(gallery.sum()), "clusters": len(sizes),
              "singletons": int((sizes == 1).sum()), "largest_cluster": int(sizes.max()),
              "candidates": len(edges), "resources": resources, "supervised_metrics": None}
    return query.drop(columns=["image_index", "group"]), result


def texas_assignments(run):
    root = run.graph_run_dir / "texas"
    summary = load_json(root / "summary.json")
    config = summary["reference_config"]
    table = pd.read_csv(root / "cluster_memberships.csv.gz")
    names = table.case.eq(config["case"]) & table.strategy.eq(config["clustering"]) & table.threshold.eq(config["threshold"])
    selected = table.loc[names, ["image_id", "cluster"]].copy()
    if not selected.image_id.is_unique:
        raise ValueError("graph ablation Texas candidate contains repeated image IDs")
    selected["dataset"] = TEXAS
    selected["identity_source"] = "novel_cluster"
    selected["predicted_identity"] = selected["cluster"].map(lambda label: f"{TEXAS}::novel::{label}")
    sizes = selected.cluster.value_counts()
    return selected.drop(columns="cluster"), {
        "queries": len(selected), "clusters": len(sizes), "singletons": int((sizes == 1).sum()),
        "largest_cluster": int(sizes.max()), "gallery_images": 0, "gallery_assigned": 0,
        "candidates": summary["pairs_per_crop_cap"], "reference": config,
        "membership_sha256": sha256_file(root / "cluster_memberships.csv.gz"), "supervised_metrics": None,
        "resources": [],
    }


def inference(run, gpus):
    start = perf_counter()
    frozen = run.frozen()
    holdout = load_json(run.target / "holdout.json")
    if holdout["frozen_sha256"] != sha256_file(run.target / "frozen_config.json"):
        raise ValueError("Official inference requires the evaluated frozen configuration")
    folder = run.target / "inference"
    folder.mkdir(parents=True, exist_ok=True)
    options = read_config(ROOT / "configs/benchmark_official.json")
    options["local_max_edge"] = run.options["inference"]["local_max_edge"]
    plans, jobs = official_plan(run, frozen, folder, options)
    schedule([(path, "extract", 0) for path, job in jobs if job["extract_indices"]], gpus)
    # Interleave methods so all cards stay busy while matching the larger species.
    schedule([(path, "match", part)
              for part in range(run.options["inference"]["match_shards"])
              for path, job in jobs if part < job["parts"]], gpus)
    predictions, summaries = [], {}
    for species, plan in plans.items():
        pred, summary = official_assignments(run.cache, species, plan)
        predictions.append(pred)
        summaries[species] = summary
    pred, summary = texas_assignments(run)
    predictions.append(pred)
    summaries[TEXAS] = summary
    final = pd.concat(predictions, ignore_index=True).sort_values("image_id")
    expected = run.cache.audit[run.cache.audit.split.eq("test")]
    if (not final.image_id.is_unique or set(final.image_id) != set(expected.image_id)
            or not final.predicted_identity.ne("").all()):
        raise ValueError("Official predictions do not cover each test image exactly once")
    final.to_csv(folder / "final_predictions.csv", index=False)
    store_json(folder / "summary.json", {
        "images": len(final), "species": summaries, "wall_seconds": perf_counter() - start,
        "gpus": gpus, "input_sha256": run.cache.digests, "evaluation_labels": None,
        "frozen_sha256": holdout["frozen_sha256"], "exported_predictions": "final_predictions.csv",
    })
    LOGGER.info("Official prediction finished for %d unlabeled images", len(final))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("mode", choices=("extract", "match"))
    parser.add_argument("part", type=int)
    args = parser.parse_args()
    worker(args.job, args.mode, args.part)
