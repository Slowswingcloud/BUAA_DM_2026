import unittest
import numpy as np
import sys
from pathlib import Path
repo_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo_root / "task2/scripts/initial"))
sys.path.insert(0, str(repo_root / "task3/scripts/initial"))

from weather_train import make_windows, split_bounds, fit_scaler, auc_ap, read_csv, tabular_features
from image_anomaly import ranking_metrics, greedy_coreset
import torch


class CoreTests(unittest.TestCase):
    def test_windows_are_past_only(self):
        a = np.arange(30, dtype=float).reshape(10, 3)
        x, y, indices = make_windows(a, target_col=2, lookback=2)
        self.assertEqual(x.shape, (8, 2, 3))
        self.assertEqual(indices.tolist(), list(range(2, 10)))
        self.assertEqual(x[0, :, 2].tolist(), [2, 5])
        self.assertEqual(y[0], 8)

    def test_scaler_ignores_non_train_rows(self):
        a = np.array([[1., 2.], [3., 4.], [100., 200.]])
        mean, std = fit_scaler(a[:2])
        np.testing.assert_allclose(mean, [2., 3.])
        np.testing.assert_allclose(std, [1., 1.])

    def test_split_is_chronological(self):
        self.assertEqual(split_bounds(100), (70, 85))

    def test_ranking_metrics(self):
        y = np.array([0, 1, 0, 1])
        s = np.array([0.1, 0.9, 0.2, 0.8])
        self.assertEqual(auc_ap(y, s), (1.0, 1.0))
        self.assertEqual(ranking_metrics(y, s)["auroc"], 1.0)

    def test_sentinel_is_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "data.csv"
            f.write_text("date,CO2 (ppm)\n2020/1/1 0:10,-9999\n", encoding="utf-8")
            _, _, values = read_csv(f)
            self.assertTrue(np.isnan(values[0, 0]))

    def test_tabular_features_use_only_window(self):
        x = np.array([[[1., 10.], [2., 20.], [3., 30.]]])
        f = tabular_features(x)
        self.assertEqual(f.shape, (1, 10))
        np.testing.assert_allclose(f[0, :2], [3., 30.])
        np.testing.assert_allclose(f[0, 2:4], [2., 20.])
        np.testing.assert_allclose(f[0, 6:8], [2., 20.])

    def test_coreset_covers_extremes(self):
        points = torch.tensor([[0., 0.], [.1, 0.], [10., 0.], [0., 10.]])
        chosen = greedy_coreset(points, 3, seed=1)
        self.assertEqual(len(chosen), 3)
        self.assertEqual(len(set(chosen.tolist())), 3)
        self.assertTrue({2, 3}.issubset(set(chosen.tolist())))


if __name__ == "__main__":
    unittest.main()
