"""One split of the prepared dataset: images, caption vectors, and spoken captions, loaded when first used."""

import csv
from functools import cached_property

import numpy as np
import torch

from common import CACHE_SIZE, CLASSES, DATA_DIR, FEATURES_DIR, RAW_DIR, audio_files, caption_file
from data_processing.audio_data import pad
from data_processing.caption_data import image_classes

# Audio and text come one per metadata row (a recording and the caption it is a reading of); images one per image.
ROW_MODALITIES = ("audio", "text")
DATA_STEPS = "run the data steps in README.md first"


def require(*files):
    for file in files:
        if not file.exists():
            raise SystemExit(f"{file} is missing: {DATA_STEPS}.")


class Split:
    # One split, restricted to images of class_names (see caption_data.image_classes); None keeps every image.
    # Images, caption vectors and clips are only read when first used, so a setup without one never pays for it.
    def __init__(self, split, class_names=None):
        self.split, self.class_names = split, class_names
        require(FEATURES_DIR / f"{split}_image_ids.txt")
        cached_ids = (FEATURES_DIR / f"{split}_image_ids.txt").read_text().split()
        cached_index = {image_id: index for index, image_id in enumerate(cached_ids)}
        with open(DATA_DIR / f"{split}_meta.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        row_images = torch.tensor([cached_index[row["image_id"]] for row in rows])
        self.metadata_rows = len(rows)
        classes, main_classes = image_classes(rows, row_images, len(cached_ids))
        keep = torch.ones(len(cached_ids), dtype=torch.bool)
        if class_names is not None:
            keep = classes[:, [list(CLASSES).index(name) for name in class_names]].any(dim=1)

        # Positions in the cached arrays of the kept images, and of the kept rows (row i of the metadata is clip i and caption vector i).
        self.cached_images = keep.nonzero().squeeze(1)
        self.cached_rows = keep[row_images].nonzero().squeeze(1)
        new_index = torch.full((len(cached_ids),), -1)
        new_index[self.cached_images] = torch.arange(len(self.cached_images))
        # The image of every row, and the rows of every image.
        self.caption_images = new_index[row_images[self.cached_rows]]
        self.image_rows = [[] for _ in self.cached_images]
        for row, image in enumerate(self.caption_images.tolist()):
            self.image_rows[image].append(row)
        self.image_ids = [cached_ids[index] for index in self.cached_images.tolist()]
        self.image_files = [RAW_DIR / split / f"{image_id}.jpg" for image_id in self.image_ids]
        # What each row says, and each image's classes (one column per class) and one main class (len(CLASSES) = OTHER), for diagnostics.
        self.texts = [rows[row]["caption"].capitalize() for row in self.cached_rows.tolist()]
        self.image_classes, self.image_main_classes = classes[self.cached_images], main_classes[self.cached_images]

    def image_texts(self, image):
        # What each caption of an image says, in metadata order.
        return [self.texts[row] for row in self.image_rows[image]]

    def main_class_name(self, image):
        # The name of an image's one clear class, or None if it has none (OTHER).
        index = int(self.image_main_classes[image])
        return list(CLASSES)[index] if index < len(CLASSES) else None

    def count(self, modality):
        return len(self.caption_images) if modality in ROW_MODALITIES else len(self.image_ids)

    def image_of(self, modality):
        # The image index of every input of a modality.
        return self.caption_images if modality in ROW_MODALITIES else torch.arange(len(self.image_ids))

    @cached_property
    def captions(self):
        # The PCA-reduced BGE-M3 vector of every row's caption.
        require(caption_file(self.split))
        return torch.from_numpy(np.load(caption_file(self.split))[self.cached_rows.numpy()]).float()

    @cached_property
    def _images(self):
        images_file = FEATURES_DIR / f"{self.split}_images_{CACHE_SIZE}.npy"
        require(images_file)
        return np.load(images_file, mmap_mode="r")

    @cached_property
    def _mels(self):
        mels_file, offsets_file = audio_files(self.split)
        require(mels_file, offsets_file)
        mels, offsets = np.load(mels_file, mmap_mode="r"), np.load(offsets_file)
        if len(offsets) - 1 != self.metadata_rows:
            raise SystemExit(f"{mels_file} does not match {self.split}_meta.csv: run cache_audio.py again.")
        return mels, offsets

    def load_images(self, indices):
        # uint8 (n, 3, CACHE_SIZE, CACHE_SIZE). Reading the memory-mapped file in index order is faster; the result keeps the order of `indices`.
        cached = self.cached_images[indices].numpy()
        order = np.argsort(cached)
        images = np.empty((len(cached), *self._images.shape[1:]), dtype=np.uint8)
        images[order] = self._images[cached[order]]
        return torch.from_numpy(images)

    def clips(self, rows):
        # (frames, N_MELS) float16 log-mel tensors of the given rows.
        mels, offsets = self._mels
        return [torch.from_numpy(np.array(mels[offsets[row]:offsets[row + 1]])) for row in self.cached_rows[rows].tolist()]

    def clip_lengths(self, rows):
        # Frames of the clips of the given rows, without reading them.
        _, offsets = self._mels
        cached = self.cached_rows[rows].numpy()
        return offsets[cached + 1] - offsets[cached]

    def inputs(self, modality, indices):
        # The raw model inputs of some rows (audio, text) or images: uint8 images, caption vectors, or padded (mels, lengths).
        if modality == "image":
            return self.load_images(indices)
        if modality == "text":
            return self.captions[indices]
        return pad(self.clips(indices))
