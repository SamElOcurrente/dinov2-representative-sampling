from __future__ import annotations

import numpy as np
import pandas as pd


def allocate_budget(sizes: dict[int, int], budget: int, min_per_cluster: int = 1) -> dict[int, int]:
    """Split the budget proportionally to cluster size (largest remainder), with a floor."""
    total = sum(sizes.values())
    budget = min(budget, total)
    alloc = {c: min(n, min_per_cluster) for c, n in sizes.items()}
    remaining = budget - sum(alloc.values())
    if remaining < 0:  # more clusters than budget: keep the largest ones
        keep = sorted(sizes, key=sizes.get, reverse=True)[:budget]
        return {c: int(c in keep) for c in sizes}
    quotas = {c: remaining * n / total for c, n in sizes.items()}
    for c, q in quotas.items():
        alloc[c] += min(int(q), sizes[c] - alloc[c])
    left = budget - sum(alloc.values())
    for c in sorted(quotas, key=lambda c: quotas[c] - int(quotas[c]), reverse=True):
        if left == 0:
            break
        if alloc[c] < sizes[c]:
            alloc[c] += 1
            left -= 1
    return alloc


def select_representatives(
    paths: list[str],
    emb: np.ndarray,
    labels: np.ndarray,
    budget: int,
    min_per_cluster: int = 1,
    dedup_threshold: float = 0.98,
) -> pd.DataFrame:
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True).clip(1e-12)
    sizes = {int(c): int((labels == c).sum()) for c in np.unique(labels)}
    alloc = allocate_budget(sizes, budget, min_per_cluster)
    rows = []
    for c, k in alloc.items():
        if k == 0:
            continue
        idx = np.where(labels == c)[0]
        centroid = emb[idx].mean(0)
        centroid /= np.linalg.norm(centroid).clip(1e-12)
        sims = emb[idx] @ centroid
        chosen: list[int] = []
        for j in idx[np.argsort(-sims)]:
            if chosen and (emb[chosen] @ emb[j]).max() > dedup_threshold:
                continue
            chosen.append(int(j))
            if len(chosen) == k:
                break
        for rank, j in enumerate(chosen):
            rows.append(
                {
                    "path": paths[j],
                    "cluster": c,
                    "cluster_size": sizes[c],
                    "similarity": float(emb[j] @ centroid),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows).sort_values(["cluster", "rank"]).reset_index(drop=True)
