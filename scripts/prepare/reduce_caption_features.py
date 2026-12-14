"""Reduces the stored BGE-M3 caption vectors to EMBEDDING_SIZE with a PCA fitted on the train captions."""

import numpy as np
import torch
from core.dataset import layout
from core.dataset.layout import CAPTIONS, EMBEDDING_SIZE, SPLITS, require
from models.bge_m3 import project



def principal_directions(vectors, size):
    # Top eigenvectors of the centred vectors' second moment, signs fixed so every machine gets the same space.
    vectors = vectors.double()
    directions = torch.linalg.eigh(vectors.T @ vectors).eigenvectors[:, -size:].flip(1)
    largest = directions.gather(0, directions.abs().argmax(dim=0, keepdim=True))
    return (directions * largest.sign()).float()


def main():
    full_files = {split: layout.full_captions(split) for split in SPLITS}
    require(CAPTIONS, *full_files.values())
    captions = {split: torch.from_numpy(np.load(file)).float() for split, file in full_files.items()}

    directions = principal_directions(captions["train"], EMBEDDING_SIZE)
    np.save(layout.CAPTION_PCA, directions.numpy())
    print(f"Captions reduced to {EMBEDDING_SIZE}-d with PCA")
    print("  split  captions  variance kept  file")
    for split, vectors in captions.items():
        kept = (vectors @ directions).square().sum() / vectors.square().sum()
        reduced = project(vectors, directions)
        np.save(layout.captions(split), reduced.numpy())
        print(f"  {split:<5}{len(reduced):>10,}{100 * kept.item():>14.1f}%  {layout.captions(split)}")
