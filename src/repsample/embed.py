from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp"}


def list_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


@torch.inference_mode()
def embed_images(
    paths: list[Path],
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 64,
    device: str | None = None,
) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=dtype).to(device).eval()

    chunks = []
    for i in tqdm(range(0, len(paths), batch_size), desc="embedding"):
        images = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
        inputs = processor(images=images, return_tensors="pt").to(device, dtype)
        hidden = model(**inputs).last_hidden_state  # (B, 1 + patches, D)
        feats = torch.cat([hidden[:, 0], hidden[:, 1:].mean(1)], dim=-1).float()
        chunks.append(torch.nn.functional.normalize(feats, dim=-1).cpu().numpy())
    return np.concatenate(chunks) if chunks else np.empty((0, 0), dtype=np.float32)


def save_embeddings(path: Path, paths: list[Path], emb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, embeddings=emb, paths=np.array([str(p) for p in paths]))


def load_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    data = np.load(path, allow_pickle=False)
    return data["paths"].tolist(), data["embeddings"]
