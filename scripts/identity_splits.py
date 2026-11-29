"""Build a new identity and duplicate-component-disjoint development protocol."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file, store_json


ROOT = Path(__file__).resolve().parents[1]


def identity_components(images, duplicate_pairs):
    parent = {str(k): str(k) for k in images.identity.unique()}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def join(a, b):
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    for _, group in images.groupby("sha256", sort=False):
        ids = group.identity.unique()
        for identity in ids[1:]:
            join(ids[0], identity)
    for row in duplicate_pairs.itertuples():
        join(row.identity_a, row.identity_b)
    return images.identity.map(root)


def sample_groups(groups, count, rng):
    """Allocate the requested partition size proportionally across size bins."""
    if count < 0 or count > len(groups):
        raise ValueError("Infeasible partition component count")
    if count == 0:
        return set()
    buckets = {int(key): value.index.to_numpy()
               for key, value in groups.groupby(np.digitize(groups.images, [2, 5, 15, 45]))}
    proportions = {key: count * len(bucket) / len(groups) for key, bucket in buckets.items()}
    quotas = {key: int(value) for key, value in proportions.items()}
    for key in sorted(buckets, key=lambda k: (-(proportions[k] - quotas[k]), k))[:count - sum(quotas.values())]:
        quotas[key] += 1
    return {group for key, bucket in buckets.items() for group in rng.permutation(bucket)[:quotas[key]]}


def assign_split(images, duplicate_pairs, prior_splits, spec):
    results = []
    for dataset, group in images.groupby("dataset"):
        group = group.copy()
        dups = duplicate_pairs[duplicate_pairs.dataset.eq(dataset)]
        group["component"] = identity_components(group, dups)
        groups = group.groupby("component").agg(images=("image_id", "size"), ids=("identity", "nunique"))
        any_previous_calib_or_holdout = set.union(*[ids["calib"] | ids["holdout"] for ids in prior_splits])
        previous_holdout = set.union(*[ids["holdout"] for ids in prior_splits])
        preferred_ids = group.loc[group.identity.isin(any_previous_calib_or_holdout), "component"]
        blocked_ids = group.loc[group.identity.isin(previous_holdout), "component"]
        num_confirm = round(len(groups) * spec["confirm_fraction"])
        num_calib = round(len(groups) * spec["calib_fraction"])
        eligible = groups[~groups.index.isin(preferred_ids)]
        strict = min(len(eligible), num_confirm)
        rng = np.random.default_rng(spec["partition_seed"] + sum(map(ord, dataset)))
        confirm = sample_groups(eligible, strict, rng)
        if len(confirm) < num_confirm:
            extra = groups[~groups.index.isin(blocked_ids) & ~groups.index.isin(confirm)]
            confirm |= sample_groups(extra, num_confirm - len(confirm), rng)
        calib = sample_groups(groups[~groups.index.isin(confirm)], num_calib, rng)
        group["partition"] = np.select([group.component.isin(confirm), group.component.isin(calib)],
                                       ["confirm", "calib"], default="fit")
        if (group.groupby("identity").partition.nunique().max() != 1
                or group.groupby("component").partition.nunique().max() != 1
                or set(group.loc[group.partition.eq("confirm"), "identity"]) & previous_holdout):
            raise ValueError(f"Partition leakage detected for {dataset}")
        results.append(group)
    return pd.concat(results).sort_values("image_index").reset_index(drop=True)


def create(project, prior, cfg):
    path = artifact_dir(project, "embedding_benchmark") / "splits"
    audit = artifact_dir(project, "identity_benchmark") / "dataset_audit/official_only"
    paths = [prior / f"seed_{seed}/assignments.csv" for seed in (7, 42, 2026)]
    prior_splits = []
    for file in paths:
        table = pd.read_csv(file, keep_default_na=False)
        prior_splits.append({p: set(table.loc[table.partition.eq(p), "identity_id"]) for p in ("fit","calib","holdout")})
    images = pd.read_csv(audit / "images.csv", keep_default_na=False)
    suspect = pd.read_csv(audit / "suspected_duplicates.csv", keep_default_na=False)
    train = images[images.split.eq("train") & images.identity.ne("")].copy()
    dups = suspect[suspect.split_a.eq("train") & suspect.split_b.eq("train") &
                   suspect.identity_a.ne("") & suspect.identity_b.ne("")]
    result = assign_split(train, dups, prior_splits, cfg)
    path.mkdir(parents=True, exist_ok=False)
    data = path / "assignments.csv"
    fields = ["image_index", "image_id", "dataset", "identity", "orientation", "date", "sha256", "component", "partition"]
    result[fields].to_csv(data, index=False)
    stats = {}
    for dataset, group in result.groupby("dataset"):
        stats[dataset] = {}
        for part, rows in group.groupby("partition"):
            histogram = rows.groupby("identity").size()
            stats[dataset][part] = {"images": len(rows), "identities": len(histogram),
                                    "multi_image_identities": int(histogram.gt(1).sum()),
                                    "components": int(rows.component.nunique()),
                                    "historical_calib_identity_overlap": len(set(rows.identity).intersection(
                                        set.union(*(p["calib"] for p in prior_splits)))),
                                    "historical_holdout_identity_overlap": len(set(rows.identity).intersection(
                                        set.union(*(p["holdout"] for p in prior_splits))))}
    manifest = {
        "seed": cfg["partition_seed"], "assignments_sha256": sha256_file(data),
        "dataset_sha256": sha256_file(audit / "images.csv"),
        "near_duplicate_candidates_sha256": sha256_file(audit / "suspected_duplicates.csv"),
        "historical_assignment_sha256": {p.parent.name: sha256_file(p) for p in paths},
        "protected": "Confirm is not scored during round 1 and contains no historical Holdout identities. "
                     "Prefer identities never in historical Calib. These identities may have been used by historical "
                     "Fit or encoder pretraining. This is a fresh evaluation for newly fitted embedding benchmark scorers.",
        "duplicate_policy": "join exact SHA-256 and identity benchmark suspect pHash-linked identities within species",
        "training_duplicate_candidate_pairs": len(dups),
        "cross_identity_duplicate_candidate_pairs": int(dups.identity_a.ne(dups.identity_b).sum()),
        "species": stats,
    }
    store_json(path / "manifest.json", manifest)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--historical-splits", required=True, type=Path)
    args = parser.parse_args()
    create(args.project, args.historical_splits, load_json(ROOT / "configs/embedding_benchmark.json"))
