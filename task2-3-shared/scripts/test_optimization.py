import sys
import unittest
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "task2/scripts/optimized"))
sys.path.insert(0, str(repo_root / "task3/scripts/optimized"))

import numpy as np
from image_optimize import aggregate, candidate_key
from weather_optimize import feature_set, prepare
from supplement_weather import prepare_fold


class OptimizationTests(unittest.TestCase):
    def test_topk_aggregation(self):
        x = np.array([[1., 2., 9., 5.]])
        self.assertEqual(float(aggregate(x, 1)[0]), 9.)
        self.assertEqual(float(aggregate(x, 3)[0]), (9+5+2)/3)

    def test_validation_selection_key(self):
        a = {"ranking": {"ap": .8}, "classification": {"f1": .6}}
        b = {"ranking": {"ap": .9}, "classification": {"f1": .5}}
        self.assertGreater(candidate_key(b), candidate_key(a))

    def test_weather_features_window_only(self):
        x = np.arange(24, dtype=float).reshape(1, 12, 2)
        self.assertEqual(feature_set(x, "stats").shape, (1, 10))
        self.assertEqual(feature_set(x, "lags").shape, (1, 34))
        self.assertEqual(feature_set(x, "multiscale").shape, (1, 46))
        self.assertEqual(feature_set(x, "multiscale_l1").shape, (1, 46))

    def test_prepare_keeps_test_targets_out_of_training(self):
        # Exercise real data only when present alongside the package.
        data = repo_root / "weather.csv"
        if not data.exists(): self.skipTest("weather.csv unavailable")
        _, x, y, previous, indices, masks = prepare(data)
        self.assertEqual(x.shape[1:], (12, 21))
        self.assertEqual((int(masks["train"].sum()), int(masks["val"].sum()), int(masks["test"].sum())),
                         (18293, 3930, 3930))
        self.assertFalse((masks["train"] & masks["test"]).any())

    def test_rolling_fold_cuts_off_future_rows(self):
        raw = np.arange(60, dtype=float).reshape(20, 3)
        x, y, previous, train, val = prepare_fold(raw, 2, 12, 16, lookback=3)
        self.assertEqual(len(x), 13)
        self.assertEqual(int(train.sum()), 9)
        self.assertEqual(int(val.sum()), 4)
        self.assertEqual(float(y[-1]), raw[15, 2])


if __name__ == "__main__": unittest.main()
