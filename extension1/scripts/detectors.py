"""Modality-agnostic reference-vector anomaly detectors (larger score = abnormal)."""
import numpy as np
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest, ExtraTreesRegressor
from sklearn.svm import OneClassSVM
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer


class VectorDetector:
    def __init__(self, kind, scale='standard', k=10, seed=2026):
        self.kind, self.scale, self.k, self.seed = kind, scale, k, seed

    def fit(self, x):
        self.scaler = {'standard': StandardScaler(), 'robust': RobustScaler(),
                       'quantile': QuantileTransformer(n_quantiles=min(200, len(x)), output_distribution='normal', random_state=self.seed)}[self.scale]
        x = self.scaler.fit_transform(x)
        self.x = x
        if self.kind in ['knn', 'density_knn']:
            self.model = NearestNeighbors(n_neighbors=min(self.k, len(x)), n_jobs=1).fit(x)
            if self.kind == 'density_knn':
                d, _ = self.model.kneighbors(x, n_neighbors=min(self.k + 1, len(x)))
                self.reference_radius = np.maximum(d[:, 1:].mean(axis=1), 1e-6)
        elif self.kind == 'lof':
            self.model = LocalOutlierFactor(n_neighbors=self.k, novelty=True, n_jobs=1).fit(x)
        elif self.kind == 'iforest':
            self.model = IsolationForest(n_estimators=250, max_samples=min(256, len(x)), random_state=self.seed, n_jobs=2).fit(x)
        elif self.kind == 'ocsvm':
            self.model = OneClassSVM(nu=.05, gamma='scale').fit(x)
        elif self.kind == 'mahalanobis':
            self.model = LedoitWolf().fit(x)
        elif self.kind == 'gmm':
            self.model = GaussianMixture(n_components=self.k, covariance_type='full', reg_covar=1e-4, random_state=self.seed, n_init=2).fit(x)
        elif self.kind == 'pca':
            self.model = PCA(n_components=min(self.k, x.shape[1] - 1), random_state=self.seed).fit(x)
        elif self.kind in ['marginal_tail', 'subspace_knn']:
            if self.kind == 'marginal_tail':
                self.sorted_columns = np.sort(x, axis=0)
            else:
                self.models = [NearestNeighbors(n_neighbors=self.k).fit(x[:, [j]]) for j in range(x.shape[1])]
        elif self.kind == 'conditional':
            self.models = []
            # OOB residuals provide a training-only scale, avoiding in-sample zero errors.
            self.residual_scales = []
            for j in range(x.shape[1]):
                features = [i for i in range(x.shape[1]) if i != j]
                model = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=5, bootstrap=True,
                                           oob_score=True, random_state=self.seed + j, n_jobs=2)
                model.fit(x[:, features], x[:, j])
                self.models.append((features, model))
                residual = np.abs(x[:, j] - model.oob_prediction_)
                self.residual_scales.append(max(np.quantile(residual, .75), 1e-6))
        else:
            raise ValueError(self.kind)
        return self

    def score(self, x):
        x = self.scaler.transform(x)
        if self.kind in ['knn', 'density_knn']:
            d, idx = self.model.kneighbors(x)
            if self.kind == 'density_knn':
                return np.mean(d / self.reference_radius[idx], axis=1)
            return d.mean(axis=1)
        if self.kind in ['lof', 'iforest', 'ocsvm', 'gmm']:
            return -self.model.score_samples(x)
        if self.kind == 'mahalanobis':
            return self.model.mahalanobis(x)
        if self.kind == 'pca':
            return np.mean((x - self.model.inverse_transform(self.model.transform(x))) ** 2, axis=1)
        if self.kind == 'marginal_tail':
            evidence = []
            for j in range(x.shape[1]):
                ref = self.sorted_columns[:, j]
                pos = np.searchsorted(ref, x[:, j], side='left')
                tail = (1 + np.minimum(pos, len(ref) - pos)) / (len(ref) + 2)
                # Continuation past observed extrema avoids tying all unseen tail values.
                spread = max(np.quantile(ref, .75) - np.quantile(ref, .25), 1e-6)
                excess = np.maximum(ref[0] - x[:, j], 0) + np.maximum(x[:, j] - ref[-1], 0)
                evidence.append(-np.log(tail) + np.log1p(excess / spread))
            return np.mean(evidence, axis=0)
        if self.kind == 'subspace_knn':
            return np.max(np.stack([model.kneighbors(x[:, [j]])[0].mean(axis=1)
                                    for j, model in enumerate(self.models)], axis=1), axis=1)
        if self.kind == 'conditional':
            residual = np.stack([np.abs(x[:, j] - model.predict(x[:, features])) / self.residual_scales[j]
                                 for j, (features, model) in enumerate(self.models)], axis=1)
            return np.mean(np.sort(residual, axis=1)[:, -2:], axis=1)
        raise ValueError(self.kind)
