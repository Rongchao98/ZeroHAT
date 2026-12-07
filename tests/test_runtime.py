import json
import tempfile
import unittest
from pathlib import Path

import torch

from zerohat.core.model import behavior
from zerohat.core.model.candidate_pool import candidates_for_mode
from zerohat.core.model.policy import ZeroHATPolicy
from zerohat.core.model.realization import _head_scores
from zerohat.core.model.sample import _load_checkpoint
from zerohat.prepare import build_environment
from zerohat.utils import Firewall, set_seed


class RuntimeTests(unittest.TestCase):
    def test_final_action_schema(self):
        self.assertEqual(
            behavior.ACTION_NAMES,
            ["keep", "recent_cellcat", "freq_cellcat", "anchor_cellcat", "recent_cat", "freq_cat"],
        )
        self.assertEqual(len(behavior.FEATURE_NAMES), 29)

    def test_backend_roundtrip_and_strict_loading(self):
        cfg = {
            "d_model": 16,
            "n_layers": 1,
            "dropout": 0.0,
            "num_options": 4,
            "max_cat_id": 8,
            "max_time_id": 99,
            "max_gap_id": 99,
            "backbone_backend": "gru_fallback",
        }
        model = ZeroHATPolicy(
            d_model=16,
            n_layers=1,
            dropout=0.0,
            num_options=4,
            max_cat_id=8,
            max_time_id=99,
            max_gap_id=99,
            encoder_backend="gru_fallback",
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            checkpoint = {"state_dict": model.state_dict(), "model_config": cfg, "metadata": {}}
            torch.save(checkpoint, path)
            loaded, _ = _load_checkpoint(path, torch.device("cpu"))
            self.assertEqual(loaded.backend, "gru_fallback")
            self.assertFalse(loaded.training)
            checkpoint["state_dict"] = dict(model.state_dict())
            checkpoint["state_dict"].pop(next(iter(checkpoint["state_dict"])))
            torch.save(checkpoint, path)
            with self.assertRaises(RuntimeError):
                _load_checkpoint(path, torch.device("cpu"))
            checkpoint["model_config"].pop("backbone_backend")
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "explicit encoder"):
                _load_checkpoint(path, torch.device("cpu"))

    def test_final_candidate_pool(self):
        context = json.loads(
            (Path(__file__).resolve().parents[1] / "examples/toy/target/context.json").read_text()
        )
        env, _ = build_environment("target", context, {"food": 3, "home": 4, "work": 5})
        result, _ = candidates_for_mode(env, "hybrid_64_supply_heavy", None, None, 3, [], 16)
        self.assertEqual(len(set(result)), len(result))
        self.assertTrue(result)
        self.assertLessEqual(len(result), 16)
        with self.assertRaises(ValueError):
            candidates_for_mode(env, "current", None, None, 3, [], 16)

    def test_only_final_fusion_mode(self):
        self.assertEqual(len(_head_scores("expanded_semantic", {})), 8)
        with self.assertRaises(ValueError):
            _head_scores("fixed_top4", {})

    def test_target_hat_firewall(self):
        firewall = Firewall("train", ["source"], ["target"])
        with self.assertRaises(RuntimeError):
            firewall.record(Path("target/train.pkl"), "target", "hat", "train")

    def test_seed_covers_torch(self):
        set_seed(42)
        first = torch.rand(8)
        set_seed(42)
        self.assertTrue(torch.equal(first, torch.rand(8)))


if __name__ == "__main__":
    unittest.main()
