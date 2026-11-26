"""Inductive density/tail variants: queries never update the fitted distribution.

HBOS/ECOD-inspired variants include explicit smoothing and out-of-support
continuation, so they are not claimed as exact PyOD reproductions.
"""
import warnings
import numpy as np
from scipy.stats import skew
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler,RobustScaler,QuantileTransformer


class DensityDetector:
    def __init__(self,kind,scale='standard',bandwidth=.5,bins=10,seed=2026):
        self.kind,self.scale,self.bandwidth,self.bins,self.seed=kind,scale,bandwidth,bins,seed

    def fit(self,x):
        x=np.asarray(x,dtype=float)
        self.scaler={'standard':StandardScaler(),'robust':RobustScaler(),
                     'quantile':QuantileTransformer(n_quantiles=min(200,len(x)),output_distribution='normal',random_state=self.seed)}[self.scale]
        z=self.scaler.fit_transform(x)
        self.low=z.min(axis=0);self.high=z.max(axis=0)
        self.spread=np.maximum(np.quantile(z,.75,axis=0)-np.quantile(z,.25,axis=0),1e-6)
        if self.kind=='kde':
            self.model=KernelDensity(kernel='gaussian',bandwidth=self.bandwidth).fit(z)
        elif self.kind=='histogram':
            self.hist=[]
            for j in range(z.shape[1]):
                count,edges=np.histogram(z[:,j],bins=self.bins)
                density=(count+.5)/(len(z)+.5*self.bins)/np.diff(edges)
                self.hist.append((density,edges))
        elif self.kind=='empirical_tail':
            self.sorted=np.sort(z,axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning)
                self.skew=np.sign(np.nan_to_num(skew(z,axis=0),nan=0.))
        else:raise ValueError(self.kind)
        return self

    def score(self,x):
        z=self.scaler.transform(np.asarray(x,dtype=float))
        if self.kind=='kde':return -self.model.score_samples(z)
        excess=np.maximum(self.low-z,0)+np.maximum(z-self.high,0)
        continuation=np.log1p(excess/self.spread)
        scores=[]
        for j in range(z.shape[1]):
            if self.kind=='histogram':
                density,edges=self.hist[j]
                indices=np.clip(np.searchsorted(edges,z[:,j],side='right')-1,0,len(density)-1)
                scores.append(-np.log(density[indices])+continuation[:,j])
            else:
                normal=self.sorted[:,j];n=len(normal)
                left=(1+np.searchsorted(normal,z[:,j],side='right'))/(n+2)
                right=(1+n-np.searchsorted(normal,z[:,j],side='left'))/(n+2)
                ul,ur=-np.log(left),-np.log(right)
                directed=ur if self.skew[j]>0 else ul if self.skew[j]<0 else ul+ur
                scores.append(np.maximum.reduce([ul,ur,directed])+continuation[:,j])
        return np.sum(scores,axis=0)
