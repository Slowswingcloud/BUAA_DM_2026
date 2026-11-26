"""Statistical scoring using exactly the same vectors supplied to an API.

No scaler is fitted here: input is already transformed by the API's frozen
normal-training mean/scale. All estimators are inductive, never query-batch fit.
"""
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors,LocalOutlierFactor


class SharedReferenceNumeric:
    def __init__(self,kind='knn1'):
        if kind not in ['knn1','knn5','knn10','density5','lof10','mahalanobis']:
            raise ValueError(kind)
        self.kind=kind

    def fit(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or len(x)<11 or not np.isfinite(x).all():raise ValueError('Need at least11 finite reference rows')
        self.dimension=x.shape[1]
        if self.kind=='mahalanobis':self.model=LedoitWolf().fit(x)
        elif self.kind=='lof10':self.model=LocalOutlierFactor(n_neighbors=10,novelty=True,n_jobs=1).fit(x)
        else:
            self.k={'knn1':1,'knn5':5,'knn10':10,'density5':5}[self.kind]
            self.model=NearestNeighbors(n_neighbors=self.k,algorithm='brute',n_jobs=1).fit(x)
            if self.kind=='density5':
                distances=self.model.kneighbors(x,n_neighbors=self.k+1)[0]
                self.radius=np.maximum(distances[:,1:].mean(axis=1),1e-6)
        return self

    def score(self,x):
        x=np.asarray(x,dtype=np.float64)
        if x.ndim!=2 or x.shape[1]!=self.dimension or not np.isfinite(x).all():raise ValueError('Wrong or nonfinite query vectors')
        if self.kind=='mahalanobis':return self.model.mahalanobis(x)
        if self.kind=='lof10':return -self.model.score_samples(x)
        distances,indices=self.model.kneighbors(x)
        if self.kind=='density5':return (distances/self.radius[indices]).mean(axis=1)
        return distances.mean(axis=1)
