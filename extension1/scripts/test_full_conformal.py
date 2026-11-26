"""Verify incremental full-conformal updates against brute-force augmentation."""
import unittest
import numpy as np
from scipy.spatial.distance import cdist
from full_conformal import FullConformalNN,FullConformalRetrieval


class FullConformalTests(unittest.TestCase):
    def test_nn_matches_brute_force_with_duplicates_and_is_batch_independent(self):
        reference=np.array([[0.,0.],[0.,0.],[1.,1.],[2.,-1.],[3.,2.]])
        queries=np.array([[.5,1.],[10.,10.],[0.,0.]])
        model=FullConformalNN().fit(reference);score,p=model.predict(queries)
        for i,q in enumerate(queries):
            all_rows=np.r_[reference,q[None,:]];d=cdist(all_rows,all_rows);np.fill_diagonal(d,np.inf)
            expected=d.min(axis=1)
            self.assertAlmostEqual(score[i],expected[-1]);self.assertAlmostEqual(p[i],np.mean(expected>=expected[-1]))
            self.assertEqual(p[i],model.predict(q)[1][0])
        np.testing.assert_allclose(p,FullConformalNN().fit(reference[::-1]).predict(queries)[1])

    def test_retrieval_updates_equal_recomputing_all_augmented_rows(self):
        rng=np.random.default_rng(2026);features=rng.normal(size=(14,5));keys=np.array([f'{i:03}' for i in range(14)])
        pool=np.arange(12)
        def scorer(index,refs):return float(np.linalg.norm(features[refs]-features[index],axis=1).mean())
        engine=FullConformalRetrieval(pool,features,keys,scorer,k=4)
        for q in [12,13]:
            result=engine.predict_one(q);augmented=np.r_[pool,q]
            scores=np.array([scorer(i,engine.neighbours(i,augmented[augmented!=i])) for i in augmented])
            np.testing.assert_allclose(result['normal_scores_updated'],scores[:-1])
            self.assertAlmostEqual(result['pvalue'],np.mean(scores>=scores[-1]))
        reversed_engine=FullConformalRetrieval(pool[::-1],features,keys,scorer,k=4)
        self.assertAlmostEqual(engine.predict_one(12)['pvalue'],reversed_engine.predict_one(12)['pvalue'])


if __name__=='__main__':unittest.main()
