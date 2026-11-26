"""Checks for leakage-sensitive splitting, score direction and calibration decisions."""
import unittest
import numpy as np
from common import grouped_normal_split, NormalCalibrator, ScoreNormalizer
from detectors import VectorDetector


class ProtocolTests(unittest.TestCase):
    def test_identical_records_cannot_cross_internal_splits(self):
        x = np.repeat(np.arange(100).reshape(-1, 1), 3, axis=0)
        splits = grouped_normal_split(x, 2026)
        self.assertEqual(sum(len(s) for s in splits), len(x))
        sets = [set(map(tuple, x[s])) for s in splits]
        for i in range(3):
            for j in range(i):
                self.assertFalse(sets[i] & sets[j])

    def test_conformal_scores_keep_ties_conservative_and_have_resolution(self):
        c = NormalCalibrator().fit([1, 2, 2, 3])
        np.testing.assert_allclose(c.p_values([-10, 2, 100]), [1, 4/5, 1/5])
        self.assertFalse(np.any(c.p_values([1000]) <= .05))

    def test_score_direction_on_heldout_clear_outliers(self):
        rng = np.random.default_rng(42)
        fit = rng.normal(size=(150, 3))
        normal, abnormal = rng.normal(size=(30, 3)), rng.normal(loc=12, size=(30, 3))
        for kind in ['knn', 'mahalanobis', 'gmm', 'ocsvm', 'iforest']:
            model = VectorDetector(kind, k=3).fit(fit)
            self.assertGreater(np.median(model.score(abnormal)), np.median(model.score(normal)), kind)

    def test_normalization_retains_unseen_tail_order(self):
        norm = ScoreNormalizer().fit(np.arange(20).reshape(-1, 1))
        s = norm.transform([[100], [101], [1000]]).ravel()
        self.assertTrue(np.all(np.diff(s) > 0))


if __name__ == '__main__':
    unittest.main()
