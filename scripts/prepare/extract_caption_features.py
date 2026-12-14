"""Encodes every caption once with the pretrained BGE-M3 and stores the centred vectors, row for row like the metadata."""
import csv
import time

import numpy as np
import torch
from core.dataset import layout
from core.dataset.layout import METADATA, SPLITS, require
from core.device import get_device
from scripts.prepare import print_progress
from models.bge_m3 import CaptionTextEncoder, centre

BATCH_SIZE = 256


def read_captions(split):
    require(METADATA, layout.metadata(split))
    with open(layout.metadata(split), newline="") as file:
        return [row["caption"] for row in csv.DictReader(file)]


def encode(text_encoder, captions, split):
    embeddings = []
    start_time = time.monotonic()
    for start in range(0, len(captions), BATCH_SIZE):
        embeddings.append(text_encoder.encode(captions[start:start + BATCH_SIZE]))
        print_progress(split, start + len(embeddings[-1]), len(captions), start_time)
    print()
    return torch.cat(embeddings)


def main():
    text_encoder = CaptionTextEncoder(get_device())
    layout.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = {split: encode(text_encoder, read_captions(split), split) for split in SPLITS}

    # Centred with the train mean, which search and any later stage must reuse: it is saved next to the vectors.
    mean = embeddings["train"].mean(dim=0)
    np.save(layout.CAPTION_MEAN, mean.numpy())
    for split in SPLITS:
        np.save(layout.full_captions(split), centre(embeddings[split], mean).numpy().astype(np.float32))
        print(f"{split}: {tuple(embeddings[split].shape)} saved to {layout.full_captions(split)}")
