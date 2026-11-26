"""Fusion preserves endpoint decisions; weight selection uses development only."""
import unittest
import numpy as np
from common import NormalCalibrator
from evidence_fusion import fit_normalizer,blend,select_weight


class FusionTests(unittest.TestCase):
    def test_endpoints_preserve_normal_tail_ranks(self):
        rng=np.random.default_rng(14);cal=rng.normal(size=(30,2));query=rng.normal(size=(20,2))
        norm=fit_normalizer(rng.normal(size=(10,2)))
        for weight,column in [(0.,0),(1.,1)]:
            expected=NormalCalibrator().fit(cal[:,column]).p_values(query[:,column])
            actual=NormalCalibrator().fit(blend(cal,norm,weight)).p_values(blend(query,norm,weight))
            np.testing.assert_array_equal(expected,actual)

    def test_shared_selection_and_tie_policy(self):
        d={'score':np.array([[.1,.4],[.2,.3],[.3,.2],[.4,.1]]),'y':np.array([0,0,1,1])}
        result=select_weight({name:d for name in ['hazelnut','zipper','thyroid']},[0.,.25,.5,.75,1.])
        self.assertEqual(result['selected_api_weight'],0.)
        self.assertEqual(set(result['normalizers']),{'hazelnut','zipper','thyroid'})


if __name__=='__main__':unittest.main()
