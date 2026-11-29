"""Replay baseline affinities and audit every official prediction and gallery anchor."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from artifact_layout import artifact_dir
from global_embeddings import config as read_benchmark_config, load_json, sha256_file, store_json
from benchmark_candidates import Run
from candidate_graph import LYNX, SALAMANDER, TEXAS, TURTLE
from infer_baseline import official_assignments, official_graph, official_plan, texas_assignments
from review_predictions import write_review
from submission_format import (
    METADATA_COLUMNS, PREDICTION_COLUMNS, SUBMISSION_COLUMNS, by_id, read_csv, validate_inputs,
)


ROOT = Path(__file__).resolve().parents[1]


def image_path(raw, row):
    resolved = (raw / row["path"]).resolve()
    if not resolved.is_relative_to(raw):
        raise ValueError(f"Invalid image path for {row['image_id']}")
    return resolved


def image_integrity(raw, official, cache):
    def hash_and_decode(row):
        path = image_path(raw, row)
        try:
            contents = path.read_bytes()
            with Image.open(BytesIO(contents)) as image:
                image.load()
            return row["image_id"], sha256(contents).hexdigest(), None
        except OSError as error:
            return row["image_id"], None, str(error)

    with ThreadPoolExecutor(max_workers=4) as pool:
        checked = list(pool.map(hash_and_decode, official.values()))
    digests, errors = {}, {}
    for image_id, value, error in checked:
        if error is None:
            digests[image_id] = value
        else:
            errors[image_id] = error
    groups = defaultdict(list)
    for image_id, digest in digests.items():
        groups[digest].append(image_id)
    exact = [ids for ids in groups.values() if len(ids) > 1]
    audit = cache.audit.set_index("image_id")
    current = {str(key): row for key, row in audit.iterrows()}
    changed = [key for key, digest in digests.items() if key not in current or current[key].sha256 != digest]
    test_hashes = set(digests.values())
    train = audit[audit.split.eq("train") & audit.sha256.isin(test_hashes)]
    train_test_exact = sorted({key for key, digest in digests.items() if digest in set(train.sha256)}, key=int)
    official_order = [int(image_id) for image_id in official]
    metadata_match = all(
        str(key) in current and current[str(key)].dataset == official[str(key)]["dataset"]
        and current[str(key)].path == official[str(key)]["path"] for key in official_order
    )

    near_file = cache.root / "dataset_audit" / cache.scope / "suspected_duplicates.csv"
    near = pd.read_csv(near_file, keep_default_na=False)
    suspect = near[near.split_a.eq("test") & near.split_b.eq("test") & ~near.exact]
    return {
        "decoded": len(digests), "decode_errors": errors, "cache_hash_mismatches": changed,
        "metadata_matches_inference_cache": metadata_match, "exact_duplicate_groups": exact,
        "exact_train_test_overlap": train_test_exact,
        "test_near_duplicate_candidates_by_species": dict(Counter(suspect.dataset)),
        "near_duplicate_source": "identity benchmark cached nonexact pHash screening; candidates only",
        "unique_test_paths": len({row["path"] for row in official.values()}),
    }


def gallery_trace(images, predicted, problem, scores, groups, cut):
    """Expose raw groups and the exact reference selected by candidate ablation for each query."""
    query = np.flatnonzero(problem["query"])
    gallery = np.flatnonzero(problem["gallery"])
    identifiers = images.image_id.to_numpy()
    identity = problem["identity"]
    raw_disagreements, assigned, conflicts = [], [], []
    for group in np.unique(groups[gallery]):
        references = gallery[groups[gallery] == group]
        members = query[groups[query] == group]
        identities = sorted(set(identity[references]))
        if len(identities) > 1:
            raw_disagreements.append({"raw_group": int(group), "distinct_gallery_identities": identities,
                                      "references": [int(identifiers[i]) for i in references],
                                      "queries": [int(identifiers[i]) for i in members]})
        for q in members:
            best = references[np.argmax(scores[q, references])]
            outside = gallery[groups[gallery] != group]
            other = outside[np.argmax(scores[q, outside])] if len(outside) else None
            same_label = predicted[str(identifiers[q])]
            if same_label["identity_source"] != "gallery" or same_label["predicted_identity"] != identity[best]:
                conflicts.append(int(identifiers[q]))
            assigned.append({
                "dataset": same_label["dataset"], "query_id": int(identifiers[q]),
                "gallery_image_id": int(identifiers[best]), "gallery_identity": identity[best],
                "raw_group": int(group), "gallery_identities_in_raw_group": len(identities),
                "affinity": float(scores[q, best]), "below_cut": bool(scores[q, best] < cut - 1e-12),
                "outside_gallery_image_id": int(identifiers[other]) if other is not None else None,
                "outside_gallery_affinity": float(scores[q, other]) if other is not None else None,
                "stronger_gallery_outside_group": bool(other is not None and scores[q, other] > scores[q, best] + 1e-12),
                "query_orientation": str(images.iloc[q].orientation),
                "gallery_orientation": str(images.iloc[best].orientation),
            })
    final = defaultdict(set)
    for row in assigned:
        final[predicted[str(row["query_id"])]["predicted_identity"]].add(row["gallery_identity"])
    return assigned, {
        "raw_groups_with_multiple_gallery_identities": raw_disagreements,
        "raw_mixed_groups_with_queries": sum(bool(row["queries"]) for row in raw_disagreements),
        "queries_in_raw_mixed_groups": sum(len(row["queries"]) for row in raw_disagreements),
        "final_clusters_with_conflicting_gallery_identities": sorted(key for key, values in final.items() if len(values) > 1),
        "prediction_reference_mismatches": conflicts,
        "below_cut_gallery_assignments": sum(row["below_cut"] for row in assigned),
        "stronger_gallery_outside_group": sum(row["stronger_gallery_outside_group"] for row in assigned),
        "gallery_assigned": len(assigned),
        "minimum_direct_affinity": min((row["affinity"] for row in assigned), default=None),
    }


def nearest_singletons(species, frame, images, scores, limit, cut):
    groups = frame.predicted_identity.value_counts()
    singles = set(frame.loc[frame.predicted_identity.map(groups).eq(1), "image_id"])
    query = np.flatnonzero(images.role.eq("query").to_numpy())
    pairs = []
    for index in query:
        row = images.iloc[index]
        if row.image_id not in singles or len(query) < 2:
            continue
        candidates = query[query != index]
        best = candidates[np.argmax(scores[index, candidates])]
        pairs.append({"dataset": species, "query_id": int(row.image_id), "neighbor_id": int(images.iloc[best].image_id),
                      "affinity": float(scores[index, best]), "threshold": cut})
    pairs.sort(key=lambda entry: (-entry["affinity"], entry["query_id"]))
    return {"singletons_with_neighbor_above_or_at_cut": sum(x["affinity"] >= cut - 1e-12 for x in pairs),
            "strongest_singleton_neighbor_pairs": pairs[:limit]}


def texas_singletons(run, frame, limit):
    config = load_json(run.graph_run_dir / "texas" / "summary.json")["reference_config"]
    all_neighbors = pd.read_csv(run.graph_run_dir / "texas" / "neighbors.csv.gz")
    rows = all_neighbors[all_neighbors.case.eq(config["case"]) & all_neighbors["rank"].eq(1)]
    sizes = frame.predicted_identity.value_counts()
    single_ids = frame.loc[frame.predicted_identity.map(sizes).eq(1), "image_id"]
    rows = rows[rows.query_image_id.isin(single_ids)].sort_values(["score", "query_image_id"], ascending=[False, True])
    cut = config["threshold"]
    pairs = [{"dataset": TEXAS, "query_id": int(row.query_image_id), "neighbor_id": int(row.neighbor_image_id),
              "affinity": float(row.score), "threshold": cut} for row in rows.head(limit).itertuples()]
    return {"singletons_with_neighbor_above_or_at_cut": int(rows.score.ge(cut - 1e-12).sum()),
            "strongest_singleton_neighbor_pairs": pairs}


def summarize_groups(frame, limit):
    sizes = frame.predicted_identity.value_counts()
    largest = sorted(sizes.items(), key=lambda item: (-item[1], item[0]))[:limit]
    return {"queries": len(frame), "clusters": len(sizes), "singletons": int(sizes.eq(1).sum()),
            "largest_cluster": int(sizes.max()), "gallery_assigned": int(frame.identity_source.eq("gallery").sum()),
            "largest_groups": [{"predicted_identity": identity, "images": frame.loc[
                frame.predicted_identity.eq(identity), "image_id"].astype(int).tolist()} for identity, _ in largest]}


def audit(project, raw, output, config):
    start = perf_counter()
    raw = raw.resolve()
    target = output / "audit"
    if target.exists():
        raise FileExistsError(f"Choose a new output: {target}")
    baseline_dir = artifact_dir(project, "candidate_ablation") / "official_only_v1"
    inf = baseline_dir / "inference"
    prediction_path = inf / "final_predictions.csv"
    original_sha = sha256_file(prediction_path)
    rows = read_csv(prediction_path, PREDICTION_COLUMNS)
    metadata = read_csv(raw / "metadata.csv", METADATA_COLUMNS, exact=False)
    sample = read_csv(raw / "sample_submission.csv", SUBMISSION_COLUMNS)
    predicted, _, official = validate_inputs(rows, metadata, sample, config["expected_queries"])
    run = Run(project, baseline_dir, load_json(ROOT / "configs" / "candidate_ablation.json"))
    frozen = run.frozen()
    inf_report = load_json(inf / "summary.json")
    if sha256_file(baseline_dir / "frozen_config.json") != inf_report["frozen_sha256"]:
        raise ValueError("Official results do not match the frozen candidate ablation configuration")
    for rel, digest in inf_report["input_sha256"].items():
        if sha256_file(run.cache.root / rel) != digest:
            raise ValueError(f"candidate ablation inference input changed: {rel}")
    for dataset in inf_report["species"].values():
        for resource in dataset["resources"]:
            for shard in resource["match_shards"]:
                if sha256_file(shard["file"]) != shard["sha256"]:
                    raise ValueError(f"candidate ablation match shard changed: {shard['file']}")

    quality = image_integrity(raw, official, run.cache)
    frame = pd.read_csv(prediction_path, keep_default_na=False)
    group_summaries = {
        species: summarize_groups(frame[frame.dataset.eq(species)], config["largest_clusters_per_species"])
        for species in config["expected_queries"]
    }
    opts = read_benchmark_config(ROOT / "configs" / "benchmark_official.json")
    opts["local_max_edge"] = frozen["config"]["inference"]["local_max_edge"]
    plans, _ = official_plan(run, frozen, inf, opts, read_only=True)
    traces, details, replays = [], {}, []
    for species, plan in plans.items():
        images = plan[0]
        cut = plan[3]["threshold"]
        graph = official_graph(run.cache, species, plan)
        found, _ = official_assignments(run.cache, species, plan, graph=graph)
        replays.append(found)
        problem, scores, groups, _ = graph
        assigned, audit_details = gallery_trace(images, predicted, problem, scores, groups, cut)
        traces.extend(assigned)
        details[species] = audit_details
        actual = frame[frame.dataset.eq(species)]
        group_summaries[species].update(nearest_singletons(species, actual, images, scores,
                                                          config["singleton_pairs_per_species"], cut))

    texas, _ = texas_assignments(run)
    replays.append(texas)
    details[TEXAS] = {"gallery_assigned": 0, "raw_groups_with_multiple_gallery_identities": [],
                      "final_clusters_with_conflicting_gallery_identities": [], "prediction_reference_mismatches": []}
    group_summaries[TEXAS].update(texas_singletons(run, texas, config["singleton_pairs_per_species"]))
    replay = pd.concat(replays, ignore_index=True)[list(PREDICTION_COLUMNS)].sort_values("image_id").reset_index(drop=True)
    exact_replay = replay.equals(frame.sort_values("image_id").reset_index(drop=True))
    unchanged = sha256_file(prediction_path) == original_sha
    for species, values in group_summaries.items():
        summary = inf_report["species"][species]
        if any(values[key] != summary[key] for key in ("queries", "clusters", "singletons", "gallery_assigned", "largest_cluster")):
            raise ValueError(f"Cluster statistics disagree with candidate ablation for {species}")
        if values["gallery_assigned"] != details[species]["gallery_assigned"]:
            raise ValueError(f"Gallery trace completeness differs for {species}")
    quality.update({
        "predictions_sha256": original_sha, "original_predictions_unchanged": unchanged,
        "prediction_rows": len(predicted), "unique_id_count": len(predicted), "blank_prediction_fields": 0,
        "counts_match_official_sample_and_metadata": True, "stable_identity_and_source_replay": exact_replay,
        "by_species": group_summaries, "elapsed_seconds": perf_counter() - start,
    })
    target.mkdir(parents=True)
    store_json(target / "data_integrity.json", quality)
    store_json(target / "gallery_conflicts.json", details)
    pd.DataFrame(traces).to_csv(target / "gallery_assignments.csv", index=False)
    integrity_ok = (
        unchanged and exact_replay and not quality["decode_errors"] and not quality["cache_hash_mismatches"]
        and quality["metadata_matches_inference_cache"] and not quality["exact_duplicate_groups"]
        and not quality["exact_train_test_overlap"] and quality["unique_test_paths"] == len(official)
    )
    if not integrity_ok or any(row["prediction_reference_mismatches"] or row["final_clusters_with_conflicting_gallery_identities"]
                               for row in details.values()):
        raise ValueError("baseline submission integrity audit detected an error. Inspect the JSON results.")
    holdout = load_json(baseline_dir / "holdout.json")
    write_review(target, raw, by_id(metadata, "metadata"), traces, group_summaries, details,
                 holdout["lynx_top50"], config)
    print(f"CPU replay reproduced {len(predicted)} identities and exposed {len(traces)} Gallery assignments")
    print("Raw gallery conflicts:", {species: len(data["raw_groups_with_multiple_gallery_identities"])
                                      for species, data in details.items()})
    print(f"Completed image and Gallery audit in {perf_counter() - start:.2f} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/submission_format.json")
    args = parser.parse_args()
    audit(args.project.resolve(), args.raw, args.output.resolve(), load_json(args.config))


if __name__ == "__main__":
    main()
