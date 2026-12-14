from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(prog="repsample")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--images", type=Path, required=True)
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--model", default="facebook/dinov2-small")
    e.add_argument("--batch-size", type=int, default=64)
    s = sub.add_parser("select")
    s.add_argument("--embeddings", type=Path, required=True)
    s.add_argument("--budget", type=int, required=True)
    s.add_argument("--method", choices=["kmeans", "hdbscan"], default="kmeans")
    s.add_argument("--clusters", type=int, default=32)
    s.add_argument("--min-cluster-size", type=int, default=20)
    s.add_argument("--min-per-cluster", type=int, default=1)
    s.add_argument("--dedup-threshold", type=float, default=0.98)
    s.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("plot")
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--output", required=True)
    args = ap.parse_args()

    if args.cmd == "embed":
        from .embed import embed_images, list_images, save_embeddings

        paths = list_images(args.images)
        save_embeddings(args.output, paths, embed_images(paths, args.model, args.batch_size))
        print(f"{len(paths)} images embedded -> {args.output}")
        return

    from .cluster import BACKEND, hdbscan, kmeans
    from .embed import load_embeddings

    paths, emb = load_embeddings(args.embeddings)
    if args.cmd == "select":
        labels = (
            kmeans(emb, args.clusters)
            if args.method == "kmeans"
            else hdbscan(emb, args.min_cluster_size)
        )
        np.save(args.output.with_suffix(".labels.npy"), labels)
        from .select import select_representatives

        df = select_representatives(
            paths, emb, labels, args.budget, args.min_per_cluster, args.dedup_threshold
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"[{BACKEND}] {labels.max() + 1} clusters, {len(df)} images -> {args.output}")
    else:
        from .plot import umap_plot

        labels = np.load(args.selection.with_suffix(".labels.npy"))
        chosen = set(pd.read_csv(args.selection)["path"])
        selected = np.array([i for i, p in enumerate(paths) if p in chosen])
        umap_plot(emb, labels, selected, args.output)


if __name__ == "__main__":
    main()
