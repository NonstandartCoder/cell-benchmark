import tempfile
import unittest
from pathlib import Path

import pandas as pd

from cellbench.reporting.leaderboard import build_leaderboard, generate_leaderboard, render_leaderboard_markdown

CONFIG = {
    "title": "Test leaderboard",
    "columns": [
        {"key": "dataset", "title": "Dataset", "direction": "context"},
        {"key": "model", "title": "Model", "direction": "context"},
        {"key": "run_status", "title": "Status", "direction": "context"},
        {"key": "auc_error", "title": "AUC (↓)", "direction": "lower_is_better", "description": "auc"},
        {"key": "mean_coverage", "title": "Coverage (up)", "direction": "higher_is_better", "description": "cov"},
    ],
    "sources": [
        {"name": "full", "pattern": "model_core_*_summary.csv", "status": "full"},
        {"name": "proof", "pattern": "model_proof_*_summary.csv", "status": "proof"},
    ],
    "protocol_note": "protocol",
    "pending_note": "PENDING_NOTE",
}


def _write_summary(path: Path, dataset: str, model: str, auc: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        "dataset": dataset, "model": model, "auc_error": auc, "mean_coverage": 0.9,
        "long_short_growth": 5.0, "mean_count_mae": 1.0,
    }]).to_csv(path, index=False)


class LeaderboardTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.results = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_empty_results_render_scaffold(self):
        markdown = render_leaderboard_markdown(self.results, CONFIG)
        self.assertIn("Test leaderboard", markdown)
        self.assertIn("PENDING_NOTE", markdown)
        self.assertIn("AUC (↓)", markdown)
        self.assertTrue(build_leaderboard(self.results, CONFIG).empty)

    def test_full_runs_appear(self):
        _write_summary(self.results / "model_core_u373_summary.csv", "PhC-C2DH-U373", "gnn", 0.05)
        frame = build_leaderboard(self.results, CONFIG)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["run_status"], "full")
        markdown = render_leaderboard_markdown(self.results, CONFIG)
        self.assertIn("gnn", markdown)
        self.assertNotIn("PENDING_NOTE", markdown)

    def test_proof_runs_hidden_by_default(self):
        _write_summary(self.results / "model_proof_u373_summary.csv", "PhC-C2DH-U373", "gnn", 0.05)
        self.assertTrue(build_leaderboard(self.results, CONFIG).empty)
        frame = build_leaderboard(self.results, CONFIG, include_proof=True)
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.iloc[0]["run_status"], "proof")

    def test_generate_writes_files(self):
        destination = generate_leaderboard(self.results, CONFIG)
        self.assertTrue(destination.exists())
        self.assertTrue((self.results / "leaderboard.md").stat().st_size > 0)
        self.assertTrue((self.results / "leaderboard.csv").exists())


if __name__ == "__main__":
    unittest.main()
