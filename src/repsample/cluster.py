"""Clustering with RAPIDS cuML on GPU when installed, scikit-learn otherwise."""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - depends on the environment
    from cuml.cluster import HDBSCAN as _HDBSCAN
    from cuml.cluster import KMeans as _KMeans

    BACKEND = "cuml"
except ImportError:
    from sklearn.cluster import HDBSCAN as _HDBSCAN
    from sklearn.cluster import KMeans as _KMeans

    BACKEND = "sklearn"


def _to_numpy(x) -> np.ndarray:
    return x.get() if hasattr(x, "get") else np.asarray(x)


def kmeans(emb: np.ndarray, n_clusters: int, seed: int = 0) -> np.ndarray:
    km = _KMeans(n_clusters=n_clusters, random_state=seed, n_init=5, max_iter=300)
    return _to_numpy(km.fit_predict(emb.astype(np.float32))).astype(int)


def hdbscan(emb: np.ndarray, min_cluster_size: int = 20) -> np.ndarray:
    labels = _to_numpy(_HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(emb)).astype(int)
    labels[labels < 0] = labels.max() + 1  # noise becomes its own group
    return labels
