import unittest


class DatasetRegistryTests(unittest.TestCase):
    def test_available_datasets_contains_planetoid_sets(self):
        from utils.data import available_datasets

        self.assertEqual(available_datasets(), ["citeseer", "cora", "pubmed"])

    def test_unknown_dataset_raises_clear_error(self):
        from utils.data import load_dataset

        with self.assertRaises(ValueError) as ctx:
            load_dataset("unknown_dataset")

        self.assertIn("Unknown dataset", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
