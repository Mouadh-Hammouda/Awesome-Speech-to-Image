"""Which inputs are each other's own, by one rule for the training loss and the evaluation, and an epoch's training batches."""

import random

import torch

from core.dataset.modality import MODALITIES


class Owner:
    # Which second inputs are each first input's own, given the indices of both modalities' inputs in a Split.
    # The own one is the exact row when both come one per row (the caption a recording is a reading of), else its image.
    # Other rows of the same image are left out: neither the own one nor a fair other. by_image owns by image even then.
    def __init__(self, data, first, first_indices, second, second_indices, by_image=False, device="cpu"):
        self.first_images = data.image_of(first)[first_indices].to(device)
        self.second_images = data.image_of(second)[second_indices].to(device)
        by_row = MODALITIES[first].per_row and MODALITIES[second].per_row and not by_image
        self.first_keys = first_indices.to(device) if by_row else self.first_images
        self.second_keys = second_indices.to(device) if by_row else self.second_images

    def own(self, firsts=slice(None)):
        # (first, second) masks for the first inputs at these positions (a slice or index tensor).
        return self.first_keys[firsts, None] == self.second_keys[None]

    def left_out(self, firsts=slice(None)):
        return (self.first_images[firsts, None] == self.second_images[None]) & ~self.own(firsts)


class Batch:
    # One training batch of a Split: its images, and its rows, each with its image.
    def __init__(self, data, images, rows):
        self.data, self.images, self.rows = data, images, rows

    def indices(self, modality):
        # The inputs a modality takes: rows, or images.
        return self.rows if MODALITIES[modality].per_row else self.images

    def owner(self, first, second, device="cpu"):
        return Owner(self.data, first, self.indices(first), second, self.indices(second), device=device)


def epoch_batches(setup, data, image_count=None):
    # Every full batch of an epoch, by Setup.batch: "images" gives each image one random row, "images, all rows" all its
    # rows, and "rows" gives each row its image, so an image is in the batch once per row. image_count keeps to the first images.
    if setup.batch == "rows":
        rows = torch.randperm(data.count("text"))
        if image_count is not None:
            rows = rows[data.caption_images[rows] < image_count]
        return [Batch(data, data.caption_images[batch], batch) for batch in rows.split(setup.batch_size) if len(batch) == setup.batch_size]
    images = torch.randperm(data.count("image") if image_count is None else min(image_count, data.count("image")))
    batches = [batch for batch in images.split(setup.batch_size) if len(batch) == setup.batch_size]
    if setup.batch == "images":
        return [Batch(data, batch, torch.tensor([random.choice(data.image_rows[image]) for image in batch.tolist()])) for batch in batches]
    return [Batch(data, batch, torch.tensor([row for image in batch.tolist() for row in data.image_rows[image]])) for batch in batches]
