"""Raw image/table entry point for the fixed K=3 shared-neighbour follow-up."""
import json
import joblib
import numpy as np
from common import BASE,digest
from cache_provenance import assert_cache_compatible
from patch_memory import aggregate_patch_scores
from run_crossfit import combine
from unified_detector import UnifiedAnomalyDetector


class UnifiedCrossfitDetector(UnifiedAnomalyDetector):
    def __init__(self,k=3,table_expert='knn'):
        super().__init__()
        if k not in [2,3,5] or table_expert not in ['knn','gmm']:
            raise ValueError('Use registered k=2/3/5 and knn/gmm table expert')
        self.folder=BASE/'results'/f'crossfit_wrn448_k{k}_seed2026'
        self.plan=json.loads((self.folder/'plan.json').read_text())
        self.table_expert=table_expert
        self.bundles={}
        self.meta=json.loads((BASE/'cache'/'wide_resnet50_2_448_d256'/'metadata.json').read_text())
        assert_cache_compatible(self.plan['image_cache_metadata_digest'],self.meta)

    def _bundle(self,domain):
        if domain not in self.bundles:
            freeze=json.loads((self.folder/domain/'freeze.json').read_text())
            assert freeze['plan_hash']==self.plan['plan_hash']
            self.bundles[domain]=joblib.load(self.folder/domain/'models.joblib')
        return self.bundles[domain]

    @staticmethod
    def _merge(scores,bundle):
        p=np.stack([c.p_values(s) for c,s in zip(bundle['calibrators'],scores)])
        rank=np.mean(np.stack([n.transform(s) for n,s in zip(bundle['normalizers'],scores)]),axis=0)
        return rank,combine(p)

    def _table(self,x):
        if x.ndim==1:
            x=x[None,:]
        if x.ndim!=2 or x.shape[1]!=6 or not len(x) or not np.isfinite(x).all():
            raise ValueError('Expected nonempty finite [n,6] raw table features')
        bundle=self._bundle('thyroid_'+self.table_expert)
        return self._merge([m.score(x) for m in bundle['models']],bundle)

    def _image(self,images,category):
        bundle=self._bundle(category)
        patches,_=self._encode_images(images,self.meta)
        scores=[aggregate_patch_scores(m.patch_distances(patches),.01) for m in bundle['models']]
        return self._merge(scores,bundle)
