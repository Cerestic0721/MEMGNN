import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class TrainingMetricsTest(unittest.TestCase):
    def test_seed_argument_defaults_to_123(self):
        from args import parse_args

        parsed = parse_args([])

        self.assertEqual(parsed.seed, 123)

    def test_metric_tracker_records_accuracy_and_loss_checkpoints(self):
        from train_pure import MetricTracker

        tracker = MetricTracker()

        tracker.update(
            epoch=0,
            train_loss=1.5,
            val_loss=0.9,
            val_acc=0.4,
            test_acc=0.5,
        )
        tracker.update(
            epoch=1,
            train_loss=1.0,
            val_loss=1.1,
            val_acc=0.8,
            test_acc=0.7,
        )
        tracker.update(
            epoch=2,
            train_loss=0.7,
            val_loss=0.8,
            val_acc=0.6,
            test_acc=0.9,
        )

        result = tracker.to_dict()

        self.assertEqual(result["best_val_loss"], 0.8)
        self.assertEqual(result["test_at_min_val_loss"], 0.9)
        self.assertEqual(result["best_val_acc"], 0.8)
        self.assertEqual(result["test_at_best_val_acc"], 0.7)
        self.assertEqual(result["best_test_seen"], 0.9)
        self.assertEqual(result["epoch_of_min_val_loss"], 2)
        self.assertEqual(result["epoch_of_best_val_acc"], 1)
        self.assertEqual(result["epoch_of_best_test_seen"], 2)
        self.assertTrue(result["loss_decreased"])

    def test_experiment_result_file_contains_required_fields(self):
        from train_pure import MetricTracker, save_experiment_result

        args = SimpleNamespace(
            dataset="cora",
            backbone_type="gcnii_plain",
            num_layers=8,
            hidden_dim=64,
            dropout=0.5,
            lr=0.01,
            weight_decay=5e-4,
            seed=123,
            use_prototype_router=True,
            num_prototypes=64,
            topk_assign=8,
            fusion_type="residual",
            residual_gamma=0.1,
            use_balance_loss=False,
            use_entropy_loss=False,
            use_proto_sep=False,
            num_epochs=500,
        )
        tracker = MetricTracker()
        tracker.update(0, 1.0, 0.8, 0.5, 0.4)

        with tempfile.TemporaryDirectory() as tmpdir:
            path = save_experiment_result(
                args=args,
                tracker=tracker,
                notes="unit-test",
                results_dir=tmpdir,
                exp_name="unit-exp",
            )

            self.assertEqual(Path(path).name, "unit-exp.json")
            content = Path(path).read_text(encoding="utf-8")

        for field in (
            '"exp_name": "unit-exp"',
            '"dataset": "cora"',
            '"best_val_loss": 0.8',
            '"test_at_min_val_loss": 0.4',
            '"best_val_acc": 0.5',
            '"test_at_best_val_acc": 0.4',
            '"best_test_seen": 0.4',
            '"notes": "unit-test"',
        ):
            self.assertIn(field, content)


if __name__ == "__main__":
    unittest.main()
