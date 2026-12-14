from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def umap_plot(emb: np.ndarray, labels: np.ndarray, selected: np.ndarray, path: str) -> None:
    import umap

    xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(emb)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab20", s=3, alpha=0.5)
    ax.scatter(
        xy[selected, 0],
        xy[selected, 1],
        facecolors="none",
        edgecolors="black",
        s=40,
        linewidths=1,
        label="selected",
    )
    ax.set_axis_off()
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
