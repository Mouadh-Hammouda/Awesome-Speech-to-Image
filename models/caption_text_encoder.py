"""Frozen BGE-M3 caption encoder with a fitted PCA projection."""

import csv
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from common import DATA_DIR, EMBEDDING_SIZE, get_device

BGE_MODEL = "BAAI/bge-m3"
PCA_FILE = DATA_DIR / f"bge_m3_pca_{EMBEDDING_SIZE}.pt"


def caption_embeddings_file(split):
    return DATA_DIR / f"{split}_bge_m3_{EMBEDDING_SIZE}.npy"


def load_bge(device):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(BGE_MODEL, device=str(device)).requires_grad_(False).eval()


def project_embeddings(dense, pca):
    reduced = (dense - pca["mean"]) @ pca["components"].T
    return F.normalize(reduced, dim=-1)


class CaptionTextEncoder:
    def __init__(self, pca, device):
        self.bge = load_bge(device)
        self.pca = pca

    def encode(self, captions):
        dense = self.bge.encode(captions, normalize_embeddings=True, show_progress_bar=False)
        return project_embeddings(torch.from_numpy(dense), self.pca).to(self.bge.device)


def encode_split(bge, split):
    with (DATA_DIR / f"{split}_meta.csv").open(newline="") as file:
        captions = [row["caption"] for row in csv.DictReader(file)]
    print(f"Encoding {len(captions):,} {split} captions", flush=True)
    return bge.encode(captions, normalize_embeddings=True, show_progress_bar=True)


def prepare_caption_embeddings():
    from sklearn.decomposition import PCA

    bge = load_bge(get_device())
    train_dense = encode_split(bge, "train")
    fitted = PCA(n_components=EMBEDDING_SIZE, svd_solver="covariance_eigh").fit(train_dense)
    pca = {"mean": torch.from_numpy(fitted.mean_), "components": torch.from_numpy(fitted.components_)}

    train = project_embeddings(torch.from_numpy(train_dense), pca)
    val = project_embeddings(torch.from_numpy(encode_split(bge, "val")), pca)
    np.save(caption_embeddings_file("train"), train.numpy())
    np.save(caption_embeddings_file("val"), val.numpy())
    torch.save(pca, PCA_FILE)


if __name__ == "__main__":
    prepare_caption_embeddings()
