import numpy as np

from repsample.cluster import kmeans
from repsample.select import allocate_budget, select_representatives


def test_allocation_is_proportional_and_exact():
    alloc = allocate_budget({0: 900, 1: 90, 2: 10}, budget=100, min_per_cluster=2)
    assert sum(alloc.values()) == 100
    assert alloc[0] > alloc[1] > alloc[2] >= 2


def test_allocation_with_more_clusters_than_budget():
    alloc = allocate_budget({i: 10 + i for i in range(10)}, budget=3)
    assert sum(alloc.values()) == 3 and alloc[9] == 1


def test_selection_covers_all_clusters_and_skips_duplicates():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16)) * 5
    emb = np.concatenate([c + rng.normal(size=(50, 16)) for c in centers])
    emb = np.concatenate([emb, emb[:5]])  # exact duplicates
    paths = [f"img_{i}.jpg" for i in range(len(emb))]
    labels = kmeans(emb, 3)
    df = select_representatives(paths, emb, labels, budget=12)
    assert len(df) == 12
    assert df.cluster.nunique() == 3
    chosen = emb[[paths.index(p) for p in df.path]]
    chosen /= np.linalg.norm(chosen, axis=1, keepdims=True)
    sims = chosen @ chosen.T - np.eye(len(chosen)) * 2
    assert sims.max() < 0.98
