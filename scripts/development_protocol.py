"""Verify the development split and load only Fit and Calib inputs."""

from pathlib import Path

import numpy as np
import pandas as pd

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file


ROOT = Path(__file__).resolve().parents[1]


def split_audit(project, config):
    embedding_dir = artifact_dir(project, "embedding_benchmark")
    recorded = load_json(embedding_dir / "run_manifest.json")
    if recorded["confirm_scored"] is not False or recorded["official_test_processed"] is not False:
        raise ValueError("Expected embedding benchmark to have left Confirm and official inference untouched")
    for name, recorded_hash in recorded["embedding_run_artifacts"].items():
        if sha256_file(embedding_dir / name) != recorded_hash:
            raise ValueError(f"embedding benchmark evidence changed: {name}")
    split_file = embedding_dir / "splits/assignments.csv"
    manifest = load_json(embedding_dir / "splits/manifest.json")
    if sha256_file(split_file) != manifest["assignments_sha256"] or manifest["seed"] != config["development_partition_seed"]:
        raise ValueError("embedding benchmark split does not match the frozen manifest")
    raw = pd.read_csv(split_file, keep_default_na=False)
    audit_dir = artifact_dir(project, "identity_benchmark") / "dataset_audit/official_only"
    audit_file, duplicate_file = audit_dir / "images.csv", audit_dir / "suspected_duplicates.csv"
    if (sha256_file(audit_file) != manifest["dataset_sha256"]
            or sha256_file(duplicate_file) != manifest["near_duplicate_candidates_sha256"]):
        raise ValueError("identity benchmark image identity audit changed")
    audit = pd.read_csv(audit_file, keep_default_na=False)
    columns = ["image_index", "image_id", "dataset", "identity", "sha256", "orientation"]
    annotated = audit[audit.split.eq("train")].sort_values("image_index")
    if (not raw.image_index.is_unique or not raw.image_id.is_unique
            or not set(raw.partition) == {"fit", "calib", "confirm"}
            or not raw[columns].reset_index(drop=True).equals(annotated[columns].reset_index(drop=True))):
        raise ValueError("Unexpected assignment rows or official image IDs")
    if any(raw.groupby(key).partition.nunique().max() != 1 for key in ("identity", "sha256", "component")):
        raise ValueError("Identity, content hash or duplicate component crosses partitions")
    suspect = pd.read_csv(duplicate_file, keep_default_na=False)
    near = suspect[suspect.split_a.eq("train") & suspect.split_b.eq("train")]
    lookup = raw.set_index("image_index").partition
    if not near.a.map(lookup).equals(near.b.map(lookup)):
        raise ValueError("A recorded near-duplicate pair crosses partitions")
    sizes = {}
    for species, rows in raw.groupby("dataset"):
        sizes[species] = {}
        for partition, part in rows.groupby("partition"):
            expected = manifest["species"][species][partition]
            count = {"images": len(part), "identities": part.identity.nunique()}
            if any(expected[k] != v for k,v in count.items()):
                raise ValueError(f"Cohort size changed for {species}/{partition}")
            sizes[species][partition] = count
    return raw[raw.partition.isin(("fit", "calib"))].copy(), {
        "seed": manifest["seed"], "assignment_sha256": manifest["assignments_sha256"],
        "cohorts": sizes, "train_near_duplicate_pairs_checked": len(near),
        "identity_overlap": False, "sha256_overlap": False, "near_duplicate_component_overlap": False,
        "confirm_scored": False, "confirm_note": "Only isolation and cohort counts checked. No Confirm model inputs.",
        "official_inference": False,
    }


def round1_cohort(project, dev, species, partition):
    if partition not in ("fit", "calib"):
        raise ValueError("This development loader only accepts Fit and Calib")
    folder = artifact_dir(project, "embedding_benchmark") / "round1" / species / partition
    image_file, pair_file = folder / "images.csv", folder / "pairs.csv"
    images = pd.read_csv(image_file, keep_default_na=False)
    pairs = pd.read_csv(pair_file, keep_default_na=False)
    fields = ["image_index", "image_id", "identity", "sha256", "orientation", "component"]
    source = dev[dev.dataset.eq(species) & dev.partition.eq(partition)].set_index("image_index", drop=False)
    if (not images.image_index.is_unique or not images.partition.eq(partition).all()
            or not images.dataset.eq(species).all()
            or not images[fields].equals(source.loc[images.image_index,fields].reset_index(drop=True))
            or not set(pairs.a).union(pairs.b) <= set(images.image_index)
            or pairs.duplicated(["a", "b"]).any()
            or not np.array_equal(pairs.same_id, pairs.a.map(source.identity).eq(pairs.b.map(source.identity)))):
        raise ValueError(f"embedding benchmark sample does not agree with the new assignment check: {species}/{partition}")
    return images, pairs, {p.name: sha256_file(p) for p in (image_file, pair_file)}
