"""Create and verify a separate local copy of the course submission materials."""

import argparse
import hashlib
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

from artifact_layout import artifact_dir
from global_embeddings import load_json, sha256_file


COURSE_FILES = (
    "final_report.md", "data_integrity.md", "gallery_audit.md", "submission_format.md",
    "environment_check.log", "pip_check.log", "unit_tests.log",
    "submission/submission.csv", "submission/submission_validation.json",
    "audit/data_integrity.json", "audit/gallery_conflicts.json", "audit/gallery_assignments.csv",
)


def package(repo, project, destination):
    if destination.exists() or destination.is_relative_to(repo):
        raise ValueError("Use a new backup archive outside the Git checkout")
    output = artifact_dir(project, "baseline_submission")
    predictions = artifact_dir(project, "candidate_ablation") / "official_only_v1" / "inference" / "final_predictions.csv"
    manifest = load_json(output / "submission/submission_validation.json")
    if (sha256_file(predictions) != manifest["raw_predictions_sha256"]
            or sha256_file(output / "submission/submission.csv") != manifest["submission_sha256"]):
        raise ValueError("The validated predictions and submission are required")
    inputs = {name: output / name for name in COURSE_FILES}
    inputs["baseline_predictions/final_predictions.csv"] = predictions
    checksums = {key: sha256_file(path) for key, path in inputs.items()}
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip()
    source = subprocess.check_output(["git", "archive", "--format=zip", "--prefix=animalclef-2026/", revision], cwd=repo)
    checksums["source.zip"] = hashlib.sha256(source).hexdigest()
    revision_record = (revision + "\n").encode()
    checksums["SOURCE_COMMIT"] = hashlib.sha256(revision_record).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in inputs.items():
            archive.write(path, name)
        archive.writestr("source.zip", source)
        archive.writestr("SOURCE_COMMIT", revision_record)
        archive.writestr("SHA256SUMS", "".join(f"{digest}  {name}\n" for name, digest in sorted(checksums.items())))
    with ZipFile(destination) as archive:
        if archive.testzip() is not None or any(hashlib.sha256(archive.read(name)).hexdigest() != digest
                                                for name, digest in checksums.items()):
            raise ValueError(f"Backup verification failed: {destination}")
    print(f"Verified {len(checksums)} backup entries, SHA-256 {sha256_file(destination)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    package(args.repo.resolve(), args.project.resolve(), args.archive.resolve())
