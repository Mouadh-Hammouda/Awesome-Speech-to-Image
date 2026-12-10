"""One split of the prepared dataset: images, caption vectors, and spoken captions, loaded when first used."""

import csv
from functools import cached_property

import numpy as np
import torch

from common import CLASSES
from data_processing.caption_data import image_classes
from data_processing.layout import AUDIO, IMAGES, METADATA, REDUCED_CAPTIONS, Layout, command, require
from data_processing.modality import MODALITIES


class Split:
    # One split, restricted to images of class_names (see caption_data.image_classes); None keeps every image.
    # Images, caption vectors and clips are only read when first used, so a setup without one never pays for it.
    # The files are those of layout, the prepared data under data/ unless another Layout is given.
    def __init__(self, split, class_names=None, layout=None):
        self.split, self.class_names, self.layout = split, class_names, layout or Layout()
        require(METADATA, self.layout.metadata(split))
        require(IMAGES, self.layout.image_ids(split))
        cached_ids = self.layout.image_ids(split).read_text().split()
        cached_index = {image_id: index for index, image_id in enumerate(cached_ids)}
        with open(self.layout.metadata(split), newline="") as file:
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
        self.image_files = [self.layout.image(split, image_id) for image_id in self.image_ids]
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
        return len(self.caption_images) if MODALITIES[modality].per_row else len(self.image_ids)

    def image_of(self, modality):
        # The image index of every input of a modality.
        return self.caption_images if MODALITIES[modality].per_row else torch.arange(len(self.image_ids))

    @cached_property
    def captions(self):
        # The PCA-reduced BGE-M3 vector of every row's caption.
        captions_file = self.layout.captions(self.split)
        require(REDUCED_CAPTIONS, captions_file)
        return torch.from_numpy(np.load(captions_file)[self.cached_rows.numpy()]).float()

    @cached_property
    def _images(self):
        images_file = self.layout.images(self.split)
        require(IMAGES, images_file)
        return np.load(images_file, mmap_mode="r")

    @cached_property
    def _mels(self):
        mels_file, offsets_file = self.layout.audio(self.split)
        require(AUDIO, mels_file, offsets_file)
        mels, offsets = np.load(mels_file, mmap_mode="r"), np.load(offsets_file)
        if len(offsets) - 1 != self.metadata_rows:
            raise SystemExit(f"{mels_file} does not match {self.layout.metadata(self.split)}: run {command(AUDIO)} again.")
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
        # The raw model inputs of some rows or images: uint8 images, caption vectors, or padded (mels, lengths).
        return MODALITIES[modality].load(self, indices)
