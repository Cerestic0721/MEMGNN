import unittest
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class BackboneRegistryCleanupTest(unittest.TestCase):
    def test_only_official_backbone_types_build(self):
        from models import build_model
        from utils.config import ModelConfig

        supported = ("tuned_gcn", "gcnii_plain")
        removed = ("gcn", "mlp", "gnncm", "gcnii")

        for backbone_type in supported:
            cfg = ModelConfig(
                in_channels=4,
                out_channels=3,
                backbone_type=backbone_type,
                hidden_dim=8,
                num_layers=2,
                dropout=0.0,
            )
            model = build_model(cfg)
            self.assertEqual(model.cfg.backbone_type, backbone_type)

        for backbone_type in removed:
            cfg = ModelConfig(
                in_channels=4,
                out_channels=3,
                backbone_type=backbone_type,
                hidden_dim=8,
                num_layers=2,
                dropout=0.0,
            )
            with self.assertRaises(ValueError):
                build_model(cfg)

    def test_legacy_gnncm_cli_parameters_are_removed(self):
        from args import parse_args

        for legacy_arg in ("--r", "--k", "--sparsity_ratio", "--alpha"):
            with self.assertRaises(SystemExit):
                parse_args([legacy_arg, "1"])

    def test_backbone_exports_do_not_include_gnncm(self):
        import models.backbones as backbones

        self.assertNotIn("GNNCMBackbone", backbones.__all__)
        with self.assertRaises(AttributeError):
            getattr(backbones, "GNNCMBackbone")


if __name__ == "__main__":
    unittest.main()
