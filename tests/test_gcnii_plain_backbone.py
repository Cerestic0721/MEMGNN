import unittest


class GCNIIPlainBackboneTest(unittest.TestCase):
    def test_build_model_gcnii_plain_baseline_shapes(self):
        import torch

        from args import parse_args
        from models import build_model
        from utils.config import build_configs
        from utils.data.base import GraphData

        data = GraphData(
            x=torch.randn(5, 3),
            edge_index=torch.tensor(
                [[0, 1, 2, 3, 4, 0, 1, 2], [1, 2, 3, 4, 0, 0, 1, 2]],
                dtype=torch.long,
            ),
        )
        label = torch.tensor([0, 1, 2, 1, 0], dtype=torch.long)
        args = parse_args([
            "--dataset", "cora",
            "--backbone_type", "gcnii_plain",
            "--use_prototype_router", "false",
            "--hidden_dim", "8",
            "--num_layers", "3",
            "--gcnii_alpha", "0.1",
            "--gcnii_theta", "0.5",
            "--device", "cpu",
        ])

        model_cfg, _ = build_configs(args, data, label)
        model = build_model(model_cfg)
        out = model(data)

        self.assertEqual(out["logits"].shape, (5, 3))
        self.assertEqual(out["node_emb"].shape, (5, 8))
        self.assertEqual(out["local_emb"].shape, (5, 8))
        self.assertIsNone(out["global_emb"])
        self.assertIsNone(out["assign"])
        self.assertIsNone(out["proto"])


if __name__ == "__main__":
    unittest.main()
