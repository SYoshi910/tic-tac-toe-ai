"""Dashboard integration tests. No training or evaluation games."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .dashboard import Dashboard
from .network import Network
from .split import load
from .train import settings, write_metrics


class DashboardTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=".")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "settings.json").write_text(json.dumps(settings(42, False)))
        self.app = Dashboard(self.root)

    def test_locked_csv_and_live_refresh(self):
        rows = [dict(game=0, dataset="training")]
        write_metrics(self.root, rows)
        self.assertEqual(self.app.summary()["rows"][-1]["game"], 0)
        rows.append(dict(game=5000, dataset="validation"))
        with patch.object(Path, "replace", side_effect=PermissionError), patch("time.sleep"):
            write_metrics(self.root, rows)
        self.assertEqual(self.app.summary()["rows"][-1]["game"], 5000)
        rows.append(dict(game=10000, dataset="training"))
        write_metrics(self.root, rows)
        self.assertEqual(self.app.summary()["rows"][-1]["game"], 10000)

    def test_checkpoint_publication_and_moves(self):
        folder = self.root / "checkpoint_020000"
        folder.mkdir()
        for name in ("A", "B"):
            Network(name, 42).save(folder / (name + ".npz"))
        self.assertEqual(self.app.checkpoints(), [])
        (folder / "state.json").write_text("{}")
        self.assertEqual(self.app.checkpoints(), [20000])
        for model in ("A", "B"):
            state = self.app.position("", model, 20000, "4", "validation")
            self.assertEqual(state["dataset"], "validation")
            self.assertEqual(len(state["scores"]), 8)
            self.assertNotIn(4, state["scores"])
            self.assertEqual(max(state["scores"].values()), state["scores"][state["pick"]])
            self.assertTrue(state["best"])

    def test_locked_before_inference(self):
        for config, pool in load().items():
            if pool == "test":
                with self.assertRaisesRegex(ValueError, "locked"):
                    self.app.position("".join(map(str, config)), "A", 0)
        with self.assertRaises(ValueError):
            self.app.position("", "A", 0, sample="test")
