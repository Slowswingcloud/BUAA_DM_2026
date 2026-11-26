"""Inductive shared-reference scoring: exact1NN and no query-batch refitting."""
import unittest
import numpy as np
from shared_reference_numeric import SharedReferenceNumeric


class SharedReferenceTests(unittest.TestCase):
    def test_actual_api_builder_has_identical_reference_and_query_values(self):
        import json
        from common import BASE
        from run_tabular import read_train
        from batched_numeric_protocol import NumericBuilder
        from run_same32_numeric import transform
        api=json.loads((BASE/'results/deepseek_pro_batch20_complete/frozen_plan.json').read_text(encoding='utf-8'))
        plan=json.loads((BASE/'results/same32_numeric_reference/frozen_plan.json').read_text(encoding='utf-8'))
        builder=NumericBuilder(api);train=read_train()
        np.testing.assert_array_equal(transform(train[plan['reference_train_rows']],plan,'rounded3'),np.array(builder.references))
        ids=plan['normal_calibration'][:10]
        np.testing.assert_array_equal(transform(train[ids],plan,'rounded3'),np.array(builder.rows([f'table_train:{i}' for i in ids])))

    def test_nearest_distance_matches_brute_force(self):
        rng=np.random.default_rng(12);ref=rng.normal(size=(32,6));query=rng.normal(size=(7,6))
        expected=np.linalg.norm(query[:,None,:]-ref[None,:,:],axis=2).min(axis=1)
        np.testing.assert_allclose(SharedReferenceNumeric().fit(ref).score(query),expected,atol=1e-12)

    def test_every_detector_is_inductive_and_batch_invariant(self):
        rng=np.random.default_rng(13);ref=rng.normal(size=(32,6));query=rng.normal(size=(7,6))
        for kind in ['knn1','knn5','knn10','density5','lof10','mahalanobis']:
            model=SharedReferenceNumeric(kind).fit(ref)
            first=model.score(query)
            contaminated=np.r_[query,np.full((4,6),10000.)]
            np.testing.assert_allclose(model.score(contaminated)[:len(query)],first,rtol=1e-10,atol=1e-10)
            np.testing.assert_allclose(np.array([model.score(q[None])[0] for q in query]),first,rtol=1e-10,atol=1e-10)


if __name__=='__main__':unittest.main()
