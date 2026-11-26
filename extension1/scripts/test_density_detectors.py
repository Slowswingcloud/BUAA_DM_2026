"""Inductive scoring and edge-case checks for the density follow-up."""
import unittest
import numpy as np
from density_detectors import DensityDetector


class DensityTests(unittest.TestCase):
    def test_query_batch_does_not_change_fitted_distribution_or_score(self):
        normal=np.random.default_rng(42).normal(size=(120,3))
        query=np.array([[.1,.2,.3],[10.,20.,30.]])
        for kind in ['kde','histogram','empirical_tail']:
            model=DensityDetector(kind).fit(normal)
            before=model.score(query)
            after=model.score(np.r_[query,np.full((40,3),1000.)])[:2]
            np.testing.assert_allclose(before,after,rtol=1e-12,atol=1e-12)
            self.assertGreater(before[1],before[0],kind)

    def test_constant_features_and_out_of_support_queries_are_finite(self):
        normal=np.column_stack([np.linspace(-1,1,100),np.zeros(100)])
        query=np.array([[0.,0.],[5.,1.],[50.,10.]])
        for kind in ['kde','histogram','empirical_tail']:
            s=DensityDetector(kind).fit(normal).score(query)
            self.assertTrue(np.isfinite(s).all(),kind)
            self.assertTrue(np.all(np.diff(s)>0),kind)


if __name__=='__main__':unittest.main()
