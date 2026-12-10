"""Ranking and lazy loading of retrieval.image_index.ImageIndex, on made-up splits and embeddings."""

import pytest
import torch
import torch.nn.functional as F

from retrieval.image_index import ImageIndex

EMBEDDINGS = {
    "val": F.normalize(torch.tensor([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [-1.0, 0.0]]), dim=-1),
    "train": F.normalize(torch.tensor([[0.0, 1.0], [1.0, 1.0]]), dim=-1),
}


class FakeSplit:
    def __init__(self, split):
        self.split = split
        self.image_files = [f"{split}/{image}.jpg" for image in range(len(EMBEDDINGS[split]))]


class FakeModel:
    # Counts how often each split is asked for, as on a first search with nothing cached.
    def __init__(self):
        self.asked = []

    def embedded(self, split, modality):
        self.asked.append((split, modality))
        return FakeSplit(split), EMBEDDINGS[split]


def files(data, images):
    return [data.image_files[image] for image in images]


def test_ranks_best_first():
    data, images, scores = ImageIndex(FakeModel()).search(torch.tensor([1.0, 0.0]), "val", 3)
    assert files(data, images) == ["val/0.jpg", "val/1.jpg", "val/2.jpg"]
    assert scores == pytest.approx([1.0, 0.6, 0.0])


def test_k_beyond_the_split_returns_every_image():
    data, images, scores = ImageIndex(FakeModel()).search(torch.tensor([0.0, 1.0]), "train", 10)
    assert files(data, images) == ["train/0.jpg", "train/1.jpg"]
    assert len(scores) == 2


def test_each_split_is_embedded_once():
    model = FakeModel()
    index = ImageIndex(model)
    assert not index.loaded("val") and not index.loaded("train")
    index.load("val")
    assert index.loaded("val") and not index.loaded("train")
    for _ in range(3):
        index.search(torch.tensor([1.0, 0.0]), "val", 2)
        index.search(torch.tensor([1.0, 0.0]), "train", 2)
    assert model.asked == [("val", "image"), ("train", "image")]
    assert index.loaded("train")
