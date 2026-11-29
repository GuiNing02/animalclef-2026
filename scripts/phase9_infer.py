"""Verify the delivered CSV or replay all final partitions from the Phase 8 caches."""
import argparse
from collections import Counter
from pathlib import Path
import re
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from phase2_eval import cluster_predictions
from phase2_features import load_json, sha256_file
from phase4_candidates import KEYS
from phase5_submission import METADATA_COLUMNS, SUBMISSION_COLUMNS, by_id, convert, read_csv
from phase6_benchmark import aligned_embeddings, similarities
from phase8_benchmark import ClusterEvaluation, coords, dense_score
from phase8_release import official_rows

ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_SHA256 = "3b762d452f604b6da37a3b4d5896fa6c20f84185b2839a4f0f63cf1ddd6ed0b3"


def verify_csv(raw, submission):
    spec = load_json(ROOT / "configs/phase5/official_only.json")
    with ZipFile(raw / "animal-clef-2026.zip") as archive:
        for name in ("metadata.csv", "sample_submission.csv"):
            if archive.read(name) != (raw / name).read_bytes():
                raise ValueError(f"Kaggle archive differs from extracted {name}")
    sample_path = raw / "sample_submission.csv"
    if sha256_file(sample_path) != spec["official_sample_sha256"]:
        raise ValueError("Unknown Kaggle sample checksum")
    sample = by_id(read_csv(sample_path, SUBMISSION_COLUMNS), "official sample")
    labels = by_id(read_csv(submission, SUBMISSION_COLUMNS), "submission")
    metadata = by_id(read_csv(raw / "metadata.csv", METADATA_COLUMNS, exact=False), "metadata")
    expected = {key: row["dataset"] for key, row in metadata.items() if row["split"] == "test"}
    if list(labels) != list(sample) or set(labels) != set(expected):
        raise ValueError("CSV must contain exactly the official Query rows in sample order")
    if Counter(expected.values()) != spec["expected_queries"]:
        raise ValueError("Unexpected official species counts")
    for image_id, row in labels.items():
        species = re.escape(expected[image_id])
        if not re.fullmatch(fr"cluster_{species}_(0|[1-9][0-9]*)", row["cluster"]):
            raise ValueError(f"Invalid cluster at image {image_id}")
    if sha256_file(submission) != SUBMISSION_SHA256:
        raise ValueError("CSV differs from the user-confirmed Phase 8 submission")
    print(f"Verified {len(labels)} queries; SHA-256 {SUBMISSION_SHA256}")


def pinned(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    return path


def cached_embeddings(project, manifest):
    artifacts = project / "artifacts"
    g = artifacts / "phase2/dinov2/official_only"
    rows = pd.read_csv(pinned(g / "rows.csv", manifest["dino_rows_sha256"]), keep_default_na=False)
    dino = pinned(g / "embeddings_l2.npy", manifest["embedding_sha256"]["DINOv2"])
    source = SimpleNamespace(rows=rows, unit=np.load(dino, mmap_mode="r", allow_pickle=False),
                             digests={"dinov2/official_only/embeddings_l2.npy": sha256_file(dino)})
    arrays, hashes = aligned_embeddings(project, artifacts / "phase6", source)
    if hashes != manifest["embedding_sha256"]:
        raise ValueError("Train feature archive differs")
    for name, parts in manifest["mega_query_parts"].items():
        for part, digest in parts.items():
            path = artifacts / "phase8/official/global" / name / part
            with np.load(pinned(path, digest), allow_pickle=False) as shard:
                indices, features = shard["image_index"], shard["embeddings"]
                arrays[name][indices] = features / np.linalg.norm(features, axis=1, keepdims=True)
    return arrays, rows


def replay(raw, project, models, output):
    if output.exists():
        raise FileExistsError(output)
    registry = load_json(models / "registry.json")
    arrays, rows = cached_embeddings(project, registry)
    raw_metadata = pinned(raw / "metadata.csv", registry["metadata_sha256"])
    data = pd.read_csv(raw_metadata, keep_default_na=False)
    data.index.name = "image_index"
    data = data.reset_index()
    if not data[list(rows)].equals(rows):
        raise ValueError("Metadata row order differs from the frozen features")

    predictions = []
    for species, spec in registry["routes"].items():
        images = data[data.dataset.eq(species) & (data.split.eq("test") | data.image_index.isin(spec["gallery"]))]
        images = images.sort_values("image_index").reset_index(drop=True)
        images["role"] = np.where(images.split.eq("test"), "query", "gallery")
        images["known"] = False
        if images.role.eq("gallery").sum() != len(spec["gallery"]) or images.loc[images.role.eq("query"), "identity"].ne("").any():
            raise ValueError(f"Invalid gallery or test metadata for {species}")
        candidates = pd.read_csv(pinned(models / spec["candidate_file"], spec["candidate_sha256"]))
        values = []
        for branch in spec["branches"]:
            files = [pd.read_csv(pinned(project / file, digest)) for file, digest in branch["files"].items()]
            stats = pd.concat(files, ignore_index=True)
            stats = stats[stats.cap.eq(branch["cap"])].drop_duplicates(KEYS)
            candidate_stats = candidates.merge(stats, on=KEYS, how="left", validate="one_to_one")
            if candidate_stats.matches.isna().any():
                raise ValueError(f"Missing local records for {species}/{branch['method']}")
            values.append(({"method":branch["method"]}, 0., candidate_stats, None))

        if spec["scoring"]["type"] == "texas_affine":
            records = values[0][2]
            a, b = coords(images, records)
            matrix = np.eye(len(images))
            confidence = records.median_confidence.to_numpy()
            matrix[a,b] = matrix[b,a] = confidence * np.clip(records.affine_inliers / spec["scoring"]["support_count"], 0, 1)
            labels = np.array([f"group_{group}" for group in
                               cluster_predictions(matrix, spec["method"], spec["threshold"])])
        else:
            model = spec["scoring"]
            global_names = list(model["globals"])
            selected = similarities({k:arrays[k] for k in global_names}, images)
            matrix = dense_score(model, images, selected, candidates, values, models)
            labels, _ = ClusterEvaluation(images).labels(matrix, spec["method"], spec["threshold"])
        predictions.append(official_rows(images, labels, species))

    output.mkdir(parents=True)
    combined = pd.concat(predictions, ignore_index=True).sort_values("image_id")
    target = output / "final_predictions.csv"
    combined.to_csv(target, index=False)
    convert(target, raw, load_json(ROOT / "configs/phase5/official_only.json"), output / "submission")
    verify_csv(raw, output / "submission/submission.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("verify", "replay"):
        p = sub.add_parser(command)
        p.add_argument("--raw", required=True, type=Path)
        if command == "verify":
            p.add_argument("--csv", default=ROOT / "submission.csv", type=Path)
        else:
            p.add_argument("--project", required=True, type=Path)
            p.add_argument("--models", required=True, type=Path)
            p.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "verify":
        verify_csv(args.raw, args.csv)
    else:
        replay(args.raw, args.project, args.models, args.out)

if __name__ == "__main__":
    main()
