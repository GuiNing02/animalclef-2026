"""Plan and complete local matching for the frozen development cohorts."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from time import perf_counter

import h5py
import numpy as np
import pandas as pd

from artifact_layout import artifact_dir, cache_field, config_matches_digest
from global_embeddings import config as benchmark_config, load_json, sha256_file, store_json
from local_matching import open_feature_cache
from benchmark_graphs import BenchmarkCache
from candidate_graph import KEYS, LYNX, SALAMANDER, TURTLE, check_descriptor, components, edge_frame, keys
from infer_baseline import match_path, worker
from benchmark_embeddings import aligned_embeddings, fixed_components, similarities
from development_protocol import ROOT, round1_cohort, split_audit


CONFIG = ROOT / "configs/release_evidence.json"
SPECIES = (LYNX, SALAMANDER, TURTLE)


def setup(project):
    config = load_json(CONFIG)
    if config["miewid"] != "disabled" or config["precision"] != "fp32":
        raise ValueError("release evaluation runs FP32 with MiewID disabled")
    dev, audit = split_audit(project, config)
    baseline_config = load_json(artifact_dir(project, "candidate_ablation") / "official_only_v1/frozen_config.json")
    graph_config = load_json(artifact_dir(project, "graph_ablation") / "official_only_v1/frozen_config.json")
    cache = BenchmarkCache(artifact_dir(project, "identity_benchmark"), graph_config["options"])
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    arrays, provenance = aligned_embeddings(project, embedding_dir, cache)
    if provenance != load_json(embedding_dir / "round1/summary.json")["embedding_sha256"]:
        raise ValueError("Aligned embeddings differ from embedding benchmark")
    return config, dev, audit, baseline_config, cache, arrays, provenance


def candidate_lists(images, scores, budgets, gallery_budget, refs_per_id, cross_budget):
    """The candidate ranker has no access to Query identities or pair labels."""
    ids = images.image_index.to_numpy()
    orient = images.orientation.to_numpy()
    gallery = images.role.eq("gallery").to_numpy()
    if scores.shape != (len(ids), len(ids)) or not np.isfinite(scores).all():
        raise ValueError("Invalid development similarity matrix")
    if not images.image_index.is_unique:
        raise ValueError("Candidate image indices must be unique")
    refer = np.flatnonzero(gallery)
    query = np.flatnonzero(~gallery)
    gallery_ids = images.loc[gallery, "identity"].to_numpy()
    qsort = np.argsort(-scores[np.ix_(query, query)], axis=1, kind="stable")
    refsort = np.argsort(-scores[np.ix_(query, refer)], axis=1, kind="stable")
    edges = {budget: set() for budget in budgets}

    def add(a, b, budget):
        edges[budget].add(tuple(sorted((int(ids[a]), int(ids[b])))))

    is_top = orient == "top"
    is_side = np.isin(orient, ("left", "right"))
    for at, row in enumerate(query):
        neighbors = query[qsort[at]]
        neighbors = neighbors[neighbors != row][:max(budgets)]
        # Preserve a view quota for Salamander, independent of the true identities.
        cross = is_side if is_top[row] else is_top if is_side[row] else np.zeros(len(ids), dtype=bool)
        if cross_budget:
            ordered = query[qsort[at]]
            cross_refs = ordered[cross[ordered]][:cross_budget]
        else:
            cross_refs = []
        seen = {}
        chosen = []
        for position in refsort[at]:
            label = gallery_ids[position]
            if label not in seen and len(seen) == gallery_budget:
                continue
            seen[label] = seen.get(label, 0) + 1
            if seen[label] <= refs_per_id:
                chosen.append(refer[position])
        for budget in budgets:
            for col in neighbors[:budget]:
                add(row, col, budget)
            for col in cross_refs:
                add(row, col, budget)
            for col in chosen:
                add(row, col, budget)
    return {budget: edge_frame(group) for budget, group in edges.items()}


def make_candidates(images, matrices, species, partition, config):
    budgets = config["calib_neighbors"] if partition == "calib" else [config["fit_neighbors"]]
    rankers = {"dino": matrices["DINOv2"]}
    if "blend" in config["candidate_rankers"][species]:
        rankers["blend"] = sum(matrices[name] * weight for name, weight in config["blend_weights"].items())
    plans = {}
    for ranker in config["candidate_rankers"][species]:
        for budget, table in candidate_lists(
            images, rankers[ranker], budgets, config["gallery_id_budget"],
            config["max_references_per_id"], config["salamander_cross_neighbors"] if species == SALAMANDER else 0,
        ).items():
            plans[f"{ranker}_{budget:02d}"] = table
    if species == SALAMANDER and partition == "calib":
        indices = np.sort(images.image_index.to_numpy())
        a, b = np.triu_indices(len(indices), 1)
        plans["all"] = pd.DataFrame({"a": indices[a], "b": indices[b]})
    return plans


def write_frame(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    frame.to_csv(temporary, index=False, compression="gzip" if path.suffix == ".gz" else None)
    temporary.replace(path)


def immutable_frame(path, frame):
    if path.exists():
        if not pd.read_csv(path, keep_default_na=False).equals(frame):
            raise ValueError(f"Saved plan changed: {path}")
    else:
        write_frame(path, frame)


def preexisting_sources(cache, project, species, choices, case):
    _, spec = components(choices, case["model"])
    result = []
    for choice, _, old, _ in fixed_components(cache, project, species, spec):
        # species benchmark evaluated DISK for all species. Lynx release evaluation needs only ALIKED.
        if species == LYNX and choice["method"] == "disk":
            continue
        prior = artifact_dir(project, "graph_ablation") / "official_only_v1/lynx_calib_matches" / choice["method"]
        if species == LYNX and prior.exists():
            rest = [pd.read_csv(path) for path in sorted(prior.glob("part_*.csv.gz"))]
            if rest:
                old = pd.concat([old, *rest], ignore_index=True)
                old = old[old.cap.eq(choice["keypoint_cap"])].drop_duplicates(KEYS)
        result.append((choice, old))
    return result


def plan_matches(project, out, cohorts, config, baseline_config, cache, arrays):
    jobs = []
    all_paths = {}
    for species, parts in cohorts.items():
        _, choices = cache.baseline_choices(species)
        case = baseline_config["species"][species]["graph_case"]
        needed = set()
        for part, images in parts.items():
            # This projection deliberately strips the Query truth before ranking.
            view = images[["image_index", "orientation", "role", "identity"]].copy()
            view.loc[view.role.ne("gallery"), "identity"] = ""
            paths = out / "candidates" / species / part
            for variant, table in make_candidates(view, similarities(arrays, view), species, part, config).items():
                immutable_frame(paths / f"{variant}.csv", table)
                needed.update(keys(table))
        original = preexisting_sources(cache, project, species, choices, case)
        baseline_match_dir = artifact_dir(project, "candidate_ablation") / "official_only_v1/inference/work" / species
        supplements = {choice["method"]: [baseline_match_dir / choice["method"] / "new_descriptors.h5"]
                       for choice, _ in original}
        for job_path, job in prepare_jobs(project, out, config, baseline_config, cache, species, edge_frame(needed), original,
                                          supplemental=supplements):
            jobs.append((job_path, job))
            all_paths[f"{species}/{job['method']}"] = str(job_path)
    return jobs, all_paths

def prepare_jobs(project, out, config, baseline_config, cache, species, union, originals, *, supplemental=None):
    checkpoints = project / "checkpoints/lightglue"
    options = benchmark_config(ROOT / "configs/benchmark_official.json")
    options["local_max_edge"] = baseline_config["config"]["inference"]["local_max_edge"]
    metadata_sha = sha256_file(Path(options["dataset_root"]) / options["metadata"])
    for choice, old in originals:
        method, variant, cap = (choice[k] for k in ("method", "variant", "keypoint_cap"))
        directory = out / "matches" / species / method
        directory.mkdir(parents=True, exist_ok=True)
        covered = union.merge(old[["a", "b", "matches"]], on=KEYS, how="left", validate="one_to_one")
        matched = covered.matches.notna()
        reused = covered.loc[matched, KEYS].merge(old, on=KEYS, validate="one_to_one")
        missing = covered.loc[~matched, KEYS].reset_index(drop=True)
        job_path = directory / "job.json"
        source = check_descriptor(cache, species, choice, checkpoints)
        facts = load_json(source.with_suffix(".json"))
        if facts["input_edge"] != options["local_max_edge"] or facts["metadata_sha256"] != metadata_sha:
            raise ValueError(f"Descriptor preprocessing mismatch: {source}")
        indices = np.unique(missing.to_numpy(dtype=np.int64))
        with h5py.File(source, "r") as h5:
            done = h5["done"][:]
            signature = h5.attrs["signature"]
            dimension = h5["descriptors"].shape[-1]
        overlay = indices[~done[indices]]
        immutable_frame(directory / "pair_plan.csv", missing)
        job = {
            "species": species, "method": method, "variant": variant, "cap": cap,
            "options": options, "descriptor_source": str(source), "checkpoints": str(checkpoints),
            "rows": str(cache.root / "dinov2" / cache.scope / "rows.csv"),
            "parts": min(config["shards_per_branch"], len(missing)),
            "extract_indices": overlay.tolist(),
            "cached_descriptor_images": int(done[indices].sum()),
            "cached_pairs": len(reused), "match_pairs": len(missing),
            "pair_plan_sha256": sha256_file(directory / "pair_plan.csv"),
        }
        saved_job = load_json(job_path) if job_path.exists() else None
        if supplemental is not None and (saved_job is None or "copied_descriptor_images" in saved_job):
            copies = reuse_descriptor_overlay(directory / "new_descriptors.h5", overlay, len(done), dimension,
                                              signature, supplemental.get(method, []))
            job["copied_descriptor_images"] = copies
        if saved_job is not None and saved_job != job:
            raise ValueError(f"Cannot reuse a changed job: {job_path}")
        store_json(job_path, job)
        old_file = directory / "reused_pairs.csv.gz"
        if not old_file.exists():
            write_frame(old_file, reused)
        elif keys(pd.read_csv(old_file)) != keys(reused):
            raise ValueError(f"Reused match keys changed: {old_file}")
        print(f"{species} {variant}/{method}: total {len(union)}, reused {len(reused)}, "
              f"match {len(missing)}, new descriptors {len(job['extract_indices'])}", flush=True)
        yield job_path, job


def reuse_descriptor_overlay(output, wanted, size, dimension, signature, sources):
    """Seed a new overlay with same-configuration rows previously extracted elsewhere."""
    copied = np.zeros(size, dtype=bool)
    if not len(wanted):
        return 0
    for source in sources:
        if not source.is_file():
            continue
        with h5py.File(source, "r") as prior:
            if prior.attrs["signature"] != signature or len(prior["done"]) != size:
                raise ValueError(f"Supplemental descriptors have incompatible provenance: {source}")
            matched = wanted[prior["done"][wanted] & ~copied[wanted]]
            if not len(matched):
                continue
            with open_feature_cache(output, size, dimension, json.loads(signature)) as target:
                for index in matched[~target["done"][matched]]:
                    count = int(prior["counts"][index])
                    for name in ("coords", "scores", "descriptors"):
                        target[name][index, :count] = prior[name][index, :count]
                    for name in ("smoke_test_cache", "counts", "sizes", "crops", "crop_method", "raw_reused"):
                        target[cache_field(target, name)][index] = prior[cache_field(prior, name)][index]
                    target["done"][index] = True
            copied[matched] = True
    return int(copied.sum())

def gpu_tasks(tasks, config, *, script=None):
    gpus = config["devices"]
    if len(gpus) != 5 or len(set(gpus)) != 5:
        raise ValueError("Select five distinct TITAN X Pascal GPUs")
    available = queue.Queue()
    for gpu in gpus:
        available.put(gpu)

    def run(task):
        manifest, operation, shard = task
        gpu = available.get()
        threads = str(config["threads_per_worker"])
        try:
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
                       OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OMP_NUM_THREADS=threads,
                       PYTHONNOUSERSITE="1")
            command = [sys.executable, "-Bu", str(Path(script or __file__).resolve()), "worker",
                       str(manifest), operation, str(shard)]
            log = manifest.parent / f"{operation}_{shard:02d}.log"
            with log.open("a", encoding="utf8") as stream:
                print(f"GPU {gpu}: {command}", file=stream, flush=True)
                subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"GPU {gpu} worker failed. See {log}") from error
        finally:
            available.put(gpu)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        for future in concurrent.futures.as_completed([pool.submit(run, task) for task in tasks]):
            future.result()


def complete_jobs(jobs, config):
    gpu_tasks([(path, "extract", 0) for path, job in jobs if job["extract_indices"]], config)
    # Interleave workloads to spread small plans and heavy plans across the same physical devices.
    tasks = [(path, "match", i) for path, job in sorted(jobs, key=lambda item: -item[1]["match_pairs"])
             for i in range(job["parts"])]
    gpu_tasks(tasks, config)
    counts = {}
    for path, job in jobs:
        folder = path.parent
        planned = pd.read_csv(folder / "pair_plan.csv")
        reused = pd.read_csv(folder / "reused_pairs.csv.gz")
        shards, runtime = [], []
        for i in range(job["parts"]):
            target = match_path(folder, job, i)
            frame = pd.read_csv(target)
            manifest = load_json(target.with_suffix(".json"))
            expected = planned.iloc[i::job["parts"]]
            if (keys(frame) != keys(expected) or len(frame) != len(expected) or frame.duplicated(KEYS).any()
                    or not frame.cap.eq(job["cap"]).all() or frame.matches.isna().any()):
                raise ValueError(f"Unexpected shard results: {target}")
            shards.append(frame)
            runtime.append({**manifest, "sha256": sha256_file(target)})
        total = pd.concat([reused, *shards], ignore_index=True).sort_values(KEYS)
        if total.duplicated(KEYS).any() or len(total) != len(planned) + len(reused) or total.matches.isna().any():
            raise ValueError(f"Match coverage failed: {folder}")
        full = folder / "complete.csv.gz"
        if not full.exists():
            write_frame(full, total)
        else:
            original = pd.read_csv(full)
            if not original[KEYS].reset_index(drop=True).equals(total[KEYS].reset_index(drop=True)):
                raise ValueError(f"Existing release evaluation output changed: {full}")
        counts[f"{job['species']}/{job['method']}"] = {
            "variant": job["variant"], "cap": job["cap"], "cached": len(reused), "computed": len(planned),
            "total": len(total), "extracted_images": len(job["extract_indices"]) - job.get("copied_descriptor_images", 0),
            "copied_descriptor_images": job.get("copied_descriptor_images", 0),
            "completed_sha256": sha256_file(full), "shards": runtime,
        }
    return counts


def progress(job_path):
    job = load_json(job_path)
    pending, parts = job["match_pairs"], job["parts"]
    finished = 0
    for index in range(parts):
        part_rows = (pending + parts - 1 - index) // parts
        shard = match_path(job_path.parent, job, index)
        if shard.is_file() and shard.with_suffix(".json").is_file():
            finished += load_json(shard.with_suffix(".json"))["completed"]
            continue
        for chunk in shard.with_name(shard.name + ".chunks").glob("*.csv.gz"):
            offset = int(chunk.name.split(".", 1)[0])
            if not 0 <= offset < part_rows or offset % 256:
                raise ValueError(f"Invalid resume chunk index: {chunk}")
            finished += min(256, part_rows - offset)
    return finished, pending


def run(project):
    begin = perf_counter()
    out = artifact_dir(project, "release_evaluation")
    completed = out / "evidence_completed.json"
    if completed.is_file():
        prior = load_json(completed)
        plan = out / "work_plan.json"
        if (prior["work_plan_sha256"] != sha256_file(plan)
                or not config_matches_digest(CONFIG, load_json(plan)["config_sha256"])):
            raise ValueError("Saved evidence does not match the requested development plan")
        for key, result in prior["sources"].items():
            if sha256_file(out / "matches" / key / "complete.csv.gz") != result["completed_sha256"]:
                raise ValueError(f"Corrupted completed evidence: {key}")
        return
    config, dev, audit, baseline_config, cache, arrays, provenance = setup(project)
    cohorts = {species: {part: round1_cohort(project, dev, species, part)[0] for part in ("fit", "calib")}
               for species in SPECIES}
    jobs, sources = plan_matches(project, out, cohorts, config, baseline_config, cache, arrays)
    store_json(out / "work_plan.json", {"config_sha256": sha256_file(CONFIG), "split": audit,
               "embeddings": provenance, "jobs": sources, "confirm_scored": False})
    facts = complete_jobs(jobs, config)
    store_json(completed, {"work_plan_sha256": sha256_file(out / "work_plan.json"),
               "sources": facts, "wall_seconds": perf_counter() - begin, "confirm_scored": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    start = modes.add_parser("development")
    start.add_argument("--project", type=Path, required=True)
    status = modes.add_parser("progress")
    status.add_argument("--project", type=Path, required=True)
    entry = modes.add_parser("worker")
    entry.add_argument("job", type=Path)
    entry.add_argument("operation", choices=("extract", "match"))
    entry.add_argument("shard", type=int)
    args = parser.parse_args()
    if args.mode == "worker":
        worker(args.job, args.operation, args.shard)
    elif args.mode == "progress":
        root = artifact_dir(args.project.resolve(), "release_evaluation")
        plan = load_json(root / "work_plan.json")
        totals = [progress(Path(path)) for path in plan["jobs"].values()]
        for (key, _), (done, count) in zip(plan["jobs"].items(), totals):
            print(f"{key:30s} {done:>8,} / {count:,}")
        print(f"Total {sum(row[0] for row in totals):,} / {sum(row[1] for row in totals):,}")
    else:
        run(args.project.resolve())
