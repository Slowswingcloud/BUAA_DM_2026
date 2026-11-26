"""Full-conformal normality ranks, recomputing affected reference scores.

Validity requires exchangeability and a permutation-equivariant fixed scoring
rule. Neither condition is established merely by running this benchmark.
"""
import numpy as np
from scipy.spatial.distance import cdist


class FullConformalNN:
    def fit(self,reference):
        self.reference=np.asarray(reference,dtype=np.float64)
        if self.reference.ndim!=2 or len(self.reference)<2 or not np.isfinite(self.reference).all():raise ValueError('Finite reference matrix required')
        d=cdist(self.reference,self.reference);np.fill_diagonal(d,np.inf)
        self.base_scores=d.min(axis=1)
        return self

    def predict(self,query):
        query=np.asarray(query,dtype=np.float64)
        if query.ndim==1:query=query[None,:]
        d=cdist(query,self.reference)
        score=d.min(axis=1)
        updated=np.minimum(d,self.base_scores[None,:])
        p=(1+(updated>=score[:,None]).sum(axis=1))/(len(self.reference)+1)
        return score,p


class FullConformalRetrieval:
    def __init__(self,pool,features,keys,scorer,k=4,base_scores=None):
        self.pool=np.asarray(pool,dtype=int)
        self.features=np.asarray(features,dtype=np.float64)
        self.keys=np.asarray(keys)
        self.scorer=scorer;self.k=k
        if len(self.pool)<=k or len(set(self.pool.tolist()))!=len(self.pool):raise ValueError('Distinct reference pool larger than k required')
        self.features=self.features/np.maximum(np.linalg.norm(self.features,axis=1,keepdims=True),1e-12)
        self.base_refs=[self.neighbours(i,self.pool[self.pool!=i]) for i in self.pool]
        self.base_scores=np.array([scorer(i,r) for i,r in zip(self.pool,self.base_refs)]) if base_scores is None else np.asarray(base_scores,dtype=float)
        if self.base_scores.shape!=(len(self.pool),) or not np.isfinite(self.base_scores).all():raise ValueError('Invalid base scores')

    def neighbours(self,index,candidates):
        candidates=np.asarray(candidates,dtype=int)
        similarities=self.features[candidates]@self.features[index]
        order=np.lexsort((self.keys[candidates],-similarities))[:self.k]
        return candidates[order]

    def predict_one(self,index):
        if index in self.pool:raise ValueError('Query must be outside the reference pool')
        refs=self.neighbours(index,self.pool)
        score=float(self.scorer(index,refs));updated=self.base_scores.copy();affected=[]
        for row,(normal,old) in enumerate(zip(self.pool,self.base_refs)):
            new=self.neighbours(normal,np.r_[old,index])
            if not np.array_equal(new,old):
                updated[row]=self.scorer(normal,new);affected.append(int(normal))
        p=float((1+np.sum(updated>=score))/(len(self.pool)+1))
        return {'score':score,'pvalue':p,'references':refs.tolist(),'affected_reference_rows':affected,
                'normal_scores_updated':updated.tolist()}
