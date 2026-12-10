"""Reduces the stored BGE-M3 caption vectors to EMBEDDING_SIZE with a PCA fitted on the train captions."""
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 data_processing/reduce_caption_features.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from common import EMBEDDING_SIZE, SPLITS
from data_processing.layout import CAPTIONS, Layout, require
from models.caption_text_encoder import PCA_FILE, project

LAYOUT = Layout()


def principal_directions(vectors, size):
    # Top eigenvectors of the centred vectors' second moment, signs fixed so every machine gets the same space.
    vectors = vectors.double()
    directions = torch.linalg.eigh(vectors.T @ vectors).eigenvectors[:, -size:].flip(1)
    largest = directions.gather(0, directions.abs().argmax(dim=0, keepdim=True))
    return (directions * largest.sign()).float()


def main():
    full_files = {split: LAYOUT.full_captions(split) for split in SPLITS}
    require(CAPTIONS, *full_files.values())
    captions = {split: torch.from_numpy(np.load(file)).float() for split, file in full_files.items()}

    directions = principal_directions(captions["train"], EMBEDDING_SIZE)
    np.save(PCA_FILE, directions.numpy())
    print(f"Captions reduced to {EMBEDDING_SIZE}-d with PCA")
    print("  split  captions  variance kept  file")
    for split, vectors in captions.items():
        kept = (vectors @ directions).square().sum() / vectors.square().sum()
        reduced = project(vectors, directions)
        np.save(LAYOUT.captions(split), reduced.numpy())
        print(f"  {split:<5}{len(reduced):>10,}{100 * kept.item():>14.1f}%  {LAYOUT.captions(split)}")


if __name__ == "__main__":
    main()
