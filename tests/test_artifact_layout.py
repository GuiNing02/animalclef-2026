"""Cover named and archived layouts without mutating an archived cache."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from artifact_layout import (
    artifact_dir, artifact_names, cache_field, config_matches_digest, normalize_record,
    resolve_recorded_file,
)


class ArtifactLayoutTests(unittest.TestCase):
    def test_reads_legacy_root_and_prefers_named_root(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            name, legacy = artifact_names("release_evaluation")
            named = project / "artifacts" / name
            archived = project / "artifacts" / legacy
            self.assertEqual(artifact_dir(project, name), named)
            archived.mkdir(parents=True)
            self.assertEqual(artifact_dir(project, name), archived)
            relative = archived.relative_to(project) / "matches.csv"
            old = project / relative
            old.write_text("original\n")
            named.mkdir()
            self.assertEqual(artifact_dir(project, name), named)
            self.assertEqual(resolve_recorded_file(project, relative), old)
            old.rename(named / old.name)
            self.assertEqual(resolve_recorded_file(project, relative), named / old.name)

    def test_normalizes_saved_names_without_rewriting_paths(self):
        _, archived = artifact_names("release_evaluation")
        old_field = cache_field({}, "embedding_dir")
        data = {old_field: f"artifacts/{archived}/matches.csv", "nested": [{"case": archived}]}
        normalized = normalize_record(data)
        self.assertEqual(normalized["embedding_dir"], data[old_field])
        self.assertEqual(normalized["nested"], [{"case": "release_candidates"}])
        self.assertIn(old_field, data)

    def test_digest_rejects_unrecognized_config_change(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "release_evidence.json"
            config.write_text("{}\n")
            digest = hashlib.sha256(config.read_bytes()).hexdigest()
            self.assertTrue(config_matches_digest(config, digest))
            config.write_text('{"seed": 1}\n')
            self.assertFalse(config_matches_digest(config, digest))
