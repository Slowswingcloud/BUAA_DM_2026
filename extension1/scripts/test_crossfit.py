"""Leakage and finite-resolution checks for cross-fit follow-up."""
import unittest
import numpy as np
from run_crossfit import grouped_folds,combine
from common import NormalCalibrator


class CrossfitTests(unittest.TestCase):
    def test_duplicate_groups_stay_together(self):
        x=np.array([[0,0],[1,1],[0,0],[2,2],[3,3],[1,1],[4,4]])
        folds=grouped_folds(x,np.arange(len(x)),3)
        self.assertEqual(sorted(np.concatenate(folds).tolist()),list(range(len(x))))
        for i,a in enumerate(folds):
            for b in folds[i+1:]:
                self.assertFalse(set(map(tuple,x[a])) & set(map(tuple,x[b])))

    def test_small_folds_cannot_reject_at_five_percent(self):
        # Even a score above every normal in every 34-row fold cannot pass .05.
        p=np.stack([NormalCalibrator().fit(np.arange(34)).p_values([999.]) for _ in range(5)])
        self.assertAlmostEqual(combine(p)[0],2/35)
        self.assertGreater(combine(p)[0],.05)

    def test_merge_caps_at_one_and_rejects_invalid_inputs(self):
        np.testing.assert_allclose(combine([[.1,.8],[.2,.9]]),[.3,1.])
        for invalid in [[[float('nan')]],[[1.1]],[.5]]:
            with self.assertRaises(ValueError):
                combine(invalid)


if __name__=='__main__':
    unittest.main()
