import copy
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import pandas as pd

from audit_predictions import gallery_trace
from submission_format import (
    METADATA_COLUMNS, PREDICTION_COLUMNS, SUBMISSION_COLUMNS, convert,
    encode_clusters, read_csv, validate_export, validate_inputs,
)


def fixture():
    metadata = [
        {"image_id": "1", "dataset": "SpeciesA", "split": "train", "identity": "knownA"},
        {"image_id": "2", "dataset": "SpeciesB", "split": "train", "identity": "knownB"},
        *[{"image_id": image_id, "dataset": dataset, "split": "test", "identity": ""}
          for image_id, dataset in [("4", "SpeciesA"), ("5", "SpeciesA"), ("6", "SpeciesA"), ("8", "SpeciesB")]],
    ]
    predictions = [
        {"image_id": image_id, "dataset": dataset, "identity_source": source, "predicted_identity": identity}
        for image_id, dataset, source, identity in [
            ("4", "SpeciesA", "gallery", "knownA"),
            ("5", "SpeciesA", "novel_cluster", "SpeciesA::novel::5"),
            ("6", "SpeciesA", "novel_cluster", "SpeciesA::novel::5"),
            ("8", "SpeciesB", "gallery", "knownB"),
        ]
    ]
    sample = [{"image_id": image_id, "cluster": f"cluster_{dataset}_22"}
              for image_id, dataset in [("8", "SpeciesB"), ("6", "SpeciesA"), ("4", "SpeciesA"), ("5", "SpeciesA")]]
    return predictions, metadata, sample, {"SpeciesA": 3, "SpeciesB": 1}


class SubmissionTests(unittest.TestCase):
    def test_stable_bijective_relabel_uses_sample_order(self):
        pred, meta, sample, counts = fixture()
        validated = validate_inputs(pred, meta, sample, counts)
        exported = encode_clusters(*validated[:2])
        again = validate_inputs(pred[::-1], meta[::-1], sample, counts)
        self.assertEqual(exported, encode_clusters(*again[:2]))
        self.assertEqual([row["image_id"] for row in exported], ["8", "6", "4", "5"])
        self.assertEqual(exported[1]["cluster"], exported[3]["cluster"])
        self.assertEqual(validate_export(exported, *validated), {"SpeciesA": 2, "SpeciesB": 1})

    def test_coverage_duplicate_empty_and_unknown_anchor_are_rejected(self):
        pred, meta, sample, counts = fixture()
        for rows, pattern in [
            (pred[:-1], "complete official test set"),
            (pred + [pred[0]], "Repeated image_id"),
            ([dict(pred[0], predicted_identity=""), *pred[1:]], "Empty"),
            ([dict(pred[0], predicted_identity="knownB"), *pred[1:]], "missing training identity"),
            ([dict(pred[0], image_id="004"), *pred[1:]], "Invalid nonnegative"),
            ([dict(pred[1], predicted_identity="SpeciesB::novel::5"), pred[0], *pred[2:]], "Invalid or colliding"),
        ]:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    validate_inputs(rows, meta, sample, counts)

    def test_validator_rejects_partitions_with_splits_or_merges(self):
        validated = validate_inputs(*fixture())
        rows = encode_clusters(*validated[:2])
        for index, replacement in [(1, "cluster_SpeciesA_99"), (2, rows[1]["cluster"])]:
            with self.subTest(index=index):
                bad = copy.deepcopy(rows)
                bad[index]["cluster"] = replacement
                with self.assertRaisesRegex(ValueError, "changed the partition"):
                    validate_export(bad, *validated)

    def test_archive_format_and_no_overwrite_on_real_entrypoint(self):
        predictions, metadata, sample, counts = fixture()
        with TemporaryDirectory() as parent:
            root = Path(parent)
            raw = root / "raw"
            raw.mkdir()
            original = root / "raw_predictions.csv"
            meta = raw / "metadata.csv"
            sample_path = raw / "sample_submission.csv"
            files = [(original, PREDICTION_COLUMNS, predictions),
                     (meta, METADATA_COLUMNS, metadata), (sample_path, SUBMISSION_COLUMNS, sample)]
            for path, columns, rows in files:
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(rows)
            archive = raw / "animal-clef-2026.zip"
            with ZipFile(archive, "w") as zip_file:
                for file in (meta, sample_path):
                    zip_file.write(file, file.name)
            baseline = original.read_bytes()
            output = root / "export"
            config = {"expected_queries": counts, "official_sample_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest()}
            result = convert(original, raw, config, output)
            self.assertTrue(result["partition_preserved"])
            self.assertEqual(original.read_bytes(), baseline)
            self.assertEqual(len(read_csv(output / "submission.csv", SUBMISSION_COLUMNS)), 4)
            with self.assertRaises(FileExistsError):
                convert(original, raw, config, output)
            with sample_path.open("a") as file:
                file.write("10,cluster_SpeciesA_1\n")
            with self.assertRaisesRegex(ValueError, "differs from the Kaggle data package"):
                convert(original, raw, config, root / "new_run")


class AnchorTests(unittest.TestCase):
    def test_mixed_raw_cluster_separated_and_weak_anchor_counted(self):
        images = pd.DataFrame({"image_id": [10, 20, 30, 40], "orientation": ["left", "right", "left", "right"]})
        predicted = {"30": {"dataset": "SpeciesA", "identity_source": "gallery", "predicted_identity": "idA"},
                     "40": {"dataset": "SpeciesA", "identity_source": "gallery", "predicted_identity": "idB"}}
        problem = {"query": np.array([False, False, True, True]),
                   "gallery": np.array([True, True, False, False]),
                   "identity": np.array(["idA", "idB", "", ""])}
        graph = np.array([[1, 0, .7, .1], [0, 1, .2, .9], [.7, .2, 1, .3], [.1, .9, .3, 1]])
        rows, result = gallery_trace(images, predicted, problem, graph, np.array([6, 6, 6, 6]), .8)
        self.assertEqual([row["gallery_image_id"] for row in rows], [10, 20])
        self.assertEqual(result["raw_mixed_groups_with_queries"], 1)
        self.assertEqual(result["queries_in_raw_mixed_groups"], 2)
        self.assertEqual(result["below_cut_gallery_assignments"], 1)
        self.assertEqual(result["final_clusters_with_conflicting_gallery_identities"], [])
        self.assertEqual(result["prediction_reference_mismatches"], [])
        predicted["30"]["predicted_identity"] = "idB"
        _, result = gallery_trace(images, predicted, problem, graph, np.array([6, 6, 6, 6]), .8)
        self.assertEqual(result["prediction_reference_mismatches"], [30])
        self.assertEqual(result["final_clusters_with_conflicting_gallery_identities"], ["idB"])


if __name__ == "__main__":
    unittest.main()
