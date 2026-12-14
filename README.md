> **Note:** This repository is a short, self-contained example of the kind of work I do in the
> private repositories of the companies I have worked for. It is not production code and it
> contains no proprietary code, data or models. Paths, datasets and endpoints are placeholders:
> point them to your own data before running anything.

# dinov2-representative-sampling

Labelling budget for 200 images out of 500,000? This tool chooses **which ones to label** so that
the sample covers the whole collection, instead of picking at random:

1. **Embed** every image with a self-supervised vision transformer (DINOv2, from Hugging Face).
2. **Cluster** the embeddings: K-Means or HDBSCAN, on GPU with RAPIDS cuML when available and
   scikit-learn otherwise.
3. **Allocate** the budget across clusters (proportional to size, with a minimum per cluster so
   rare groups are not lost).
4. **Rank** images inside each cluster by cosine similarity to the centroid, keeping the most
   typical ones and skipping near-duplicates.
5. **Visualise** the collection and the selection with UMAP.

## Usage

```bash
uv sync --extra dev

# 1. embeddings (batched, fp16 on GPU, cached to .npy)
uv run repsample embed --images /path/to/your/images --output work/embeddings.npz \
    --model facebook/dinov2-small --batch-size 64

# 2-4. clustering + selection
uv run repsample select --embeddings work/embeddings.npz --budget 200 \
    --method kmeans --clusters 40 --output work/selection.csv

# 5. plot
uv run repsample plot --embeddings work/embeddings.npz --selection work/selection.csv \
    --output work/umap.png
```

`selection.csv` has one row per chosen image: `path, cluster, cluster_size, similarity, rank`.

## Notes

- Any `AutoModel` vision backbone works (`--model facebook/dinov2-base`, `.../dinov2-large`…).
  The embedding is the CLS token concatenated with the mean of the patch tokens, L2-normalised.
- `--method hdbscan` finds the number of clusters by itself; noise points form their own group.
- Near-duplicates (cosine > `--dedup-threshold`, default 0.98) are skipped during selection.
