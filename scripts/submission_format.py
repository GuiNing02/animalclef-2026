"""Convert frozen predictions to the format verified against the packaged Kaggle sample."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile

from global_embeddings import load_json, sha256_file, store_json


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_COLUMNS = ("image_id", "dataset", "identity_source", "predicted_identity")
SUBMISSION_COLUMNS = ("image_id", "cluster")
METADATA_COLUMNS = ("image_id", "dataset", "split", "identity", "path", "orientation")
CLUSTER = re.compile(r"cluster_([A-Za-z0-9]+)_(0|[1-9][0-9]*)")
INTEGER = re.compile(r"0|[1-9][0-9]*")


def read_csv(path, columns, *, exact=True):
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        actual = tuple(reader.fieldnames or ())
        if len(actual) != len(set(actual)) or (actual != columns if exact else not set(columns) <= set(actual)):
            raise ValueError(f"Unexpected columns in {path.name}: {actual}")
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Malformed CSV row in {path.name}, line {reader.line_num}")
            rows.append(row)
        return rows


def by_id(rows, label):
    indexed = {}
    for row in rows:
        image_id = row["image_id"]
        if not INTEGER.fullmatch(image_id):
            raise ValueError(f"Invalid nonnegative integer image_id in {label}: {image_id!r}")
        if image_id in indexed:
            raise ValueError(f"Repeated image_id {image_id} in {label}")
        indexed[image_id] = row
    return indexed


def validate_inputs(predictions, metadata, sample, expected_counts):
    ordered = by_id(sample, "official sample")
    official = {key: row for key, row in by_id(metadata, "metadata").items() if row["split"] == "test"}
    predicted = by_id(predictions, "frozen predictions")
    if set(predicted) != set(official) or set(ordered) != set(official):
        raise ValueError("Prediction, sample and metadata must cover the same complete official test set")
    if Counter(x["dataset"] for x in official.values()) != expected_counts:
        raise ValueError("Unexpected official query count by dataset")
    known = {(row["dataset"], row["identity"]) for row in metadata if row["split"] == "train" and row["identity"]}
    namespace = {}
    for image_id, sample_row in ordered.items():
        row = predicted[image_id]
        dataset = official[image_id]["dataset"]
        example = CLUSTER.fullmatch(sample_row["cluster"])
        if not example or example[1] != dataset:
            raise ValueError(f"Official set does not match the sample cluster namespace: {image_id}")
        if row["dataset"] != dataset:
            raise ValueError(f"Wrong prediction dataset for image {image_id}")
        identity = row["predicted_identity"]
        if not identity or identity != identity.strip():
            raise ValueError(f"Empty or noncanonical predicted identity for image {image_id}")
        source = row["identity_source"]
        if source == "gallery":
            if (dataset, identity) not in known:
                raise ValueError(f"Prediction references a missing training identity: {identity}")
        elif source == "novel_cluster":
            if ((dataset, identity) in known
                    or not re.fullmatch(re.escape(dataset) + r"::novel::(0|[1-9][0-9]*)", identity)):
                raise ValueError(f"Invalid or colliding novel identity: {identity}")
        else:
            raise ValueError(f"Unknown identity source: {source}")
        owner = dataset, source
        if namespace.setdefault(identity, owner) != owner:
            raise ValueError(f"Predicted identity crosses dataset or source: {identity}")
        if official[image_id]["identity"]:
            raise ValueError("Unexpected ground truth in public test metadata")
    return predicted, ordered, official


def encode_clusters(predicted, ordered):
    groups = defaultdict(dict)
    for image_id, row in predicted.items():
        members = groups[row["dataset"]]
        identity = row["predicted_identity"]
        members[identity] = min(members.get(identity, int(image_id)), int(image_id))
    mapping = {
        (dataset, identity): f"cluster_{dataset}_{index}"
        for dataset, identities in groups.items()
        for index, identity in enumerate(sorted(identities, key=identities.get))
    }
    result = [{
        "image_id": image_id,
        "cluster": mapping[predicted[image_id]["dataset"], predicted[image_id]["predicted_identity"]],
    } for image_id in ordered]
    return result


def validate_export(rows, predicted, ordered, official):
    observed = by_id(rows, "submission")
    if list(observed) != list(ordered):
        raise ValueError("Submission rows must cover the official sample in its original order")
    forward, reverse = {}, {}
    for image_id, row in observed.items():
        label = row["cluster"]
        match = CLUSTER.fullmatch(label)
        dataset = official[image_id]["dataset"]
        if not match or match[1] != dataset:
            raise ValueError(f"Invalid submission cluster namespace: {label}")
        raw = dataset, predicted[image_id]["predicted_identity"]
        if forward.setdefault(raw, label) != label or reverse.setdefault(label, raw) != raw:
            raise ValueError("Submission relabeling changed the partition (split or merge)")
    return Counter(dataset for dataset, _ in forward)


def convert(prediction_path, raw_root, config, target, archive_name="animal-clef-2026.zip"):
    if target.exists() or target.resolve() == prediction_path.resolve():
        raise FileExistsError(f"Choose a new output directory: {target}")
    with ZipFile(raw_root / archive_name) as archive:
        for basename in ("sample_submission.csv", "metadata.csv"):
            packaged = archive.read(basename)
            if packaged != (raw_root / basename).read_bytes():
                raise ValueError(f"Extracted {basename} differs from the Kaggle data package")
            if basename == "sample_submission.csv":
                source_sample_hash = hashlib.sha256(packaged).hexdigest()
    if source_sample_hash != config["official_sample_sha256"]:
        raise ValueError("Kaggle sample does not match the reviewed baseline submission format evidence")
    input_digest = sha256_file(prediction_path)
    predictions = read_csv(prediction_path, PREDICTION_COLUMNS)
    metadata = read_csv(raw_root / "metadata.csv", METADATA_COLUMNS, exact=False)
    sample = read_csv(raw_root / "sample_submission.csv", SUBMISSION_COLUMNS)
    predicted, ordered, official = validate_inputs(predictions, metadata, sample, config["expected_queries"])
    rows = encode_clusters(predicted, ordered)
    target.mkdir(parents=True)
    csv_file = target / "submission.csv"
    with csv_file.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SUBMISSION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    generated = read_csv(csv_file, SUBMISSION_COLUMNS)
    cluster_counts = validate_export(generated, predicted, ordered, official)
    if sha256_file(prediction_path) != input_digest:
        raise ValueError("Frozen predictions changed during conversion")
    manifest = {
        "status": "passed", "rows": len(generated), "columns": list(SUBMISSION_COLUMNS),
        "field_types": {"image_id": "nonnegative integer", "cluster": "string"},
        "cluster_pattern": "cluster_<dataset>_<nonnegative integer>", "encoding": "UTF-8, LF, no BOM",
        "row_order": "official sample_submission.csv", "extra_metadata_columns": 0,
        "partition_preserved": True, "cluster_counts": dict(cluster_counts),
        "sample_sha256": source_sample_hash, "metadata_sha256": sha256_file(raw_root / "metadata.csv"),
        "raw_predictions_sha256": input_digest, "submission_sha256": sha256_file(csv_file),
        "online_acceptance": "not verified (no upload)",
    }
    store_json(target / "submission_validation.json", manifest)
    print(f"Validated {len(generated)} rows and {sum(cluster_counts.values())} unique cluster labels")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/submission_format.json")
    args = parser.parse_args()
    convert(args.predictions, args.raw, load_json(args.config), args.output)


if __name__ == "__main__":
    main()
