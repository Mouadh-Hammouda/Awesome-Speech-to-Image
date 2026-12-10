"""Training batches and the one rule of which inputs are each other's own, on a tiny hand-built split."""

from types import SimpleNamespace

import pytest
import torch

from training.batches import Batch, Owner, epoch_batches
from training.losses import contrastive


class Data:
    # A Split stand-in: rows (audio, text) with the image of each, and the rows of each image.
    def __init__(self, caption_images):
        self.caption_images = torch.tensor(caption_images)
        self.image_rows = [[] for _ in range(int(self.caption_images.max()) + 1)]
        for row, image in enumerate(caption_images):
            self.image_rows[image].append(row)

    def count(self, modality):
        return len(self.image_of(modality))

    def image_of(self, modality):
        return self.caption_images if modality in ("audio", "text") else torch.arange(len(self.image_rows))


# 7 images with 1 to 3 rows each, 14 rows.
DATA = Data([0, 0, 1, 2, 2, 2, 3, 4, 4, 5, 5, 6, 6, 6])


def batches(kind, size=3):
    torch.manual_seed(0)
    return epoch_batches(SimpleNamespace(batch=kind, batch_size=size), DATA)


def test_image_batches_give_each_image_one_of_its_rows():
    found = batches("images")
    # 7 images make 2 full batches of 3; the last image is dropped.
    assert len(found) == 2
    for batch in found:
        assert batch.indices("image").shape == batch.indices("audio").shape == (3,)
        assert torch.equal(DATA.caption_images[batch.indices("text")], batch.indices("image"))
    assert len(set(torch.cat([batch.images for batch in found]).tolist())) == 6


def test_image_batches_with_all_rows_give_each_image_every_row():
    for batch in batches("images, all rows"):
        assert batch.indices("image").shape == (3,)
        assert batch.indices("audio").tolist() == [row for image in batch.images.tolist() for row in DATA.image_rows[image]]


def test_row_batches_give_each_row_its_image():
    found = batches("rows", size=4)
    # 14 rows make 3 full batches of 4.
    assert len(found) == 3
    for batch in found:
        assert batch.indices("text").shape == batch.indices("image").shape == (4,)
        assert torch.equal(DATA.caption_images[batch.indices("audio")], batch.indices("image"))
    assert len(set(torch.cat([batch.rows for batch in found]).tolist())) == 12


# Rows 0 and 1 are of image 0, row 2 of image 1, rows 3 and 4 of image 2.
BATCH = Batch(DATA, torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2, 3, 4]))


def test_row_to_row_owns_the_exact_row_and_leaves_out_the_others_of_its_image():
    owner = BATCH.owner("audio", "text")
    assert torch.equal(owner.own(), torch.eye(5, dtype=torch.bool))
    left_out = torch.zeros(5, 5, dtype=torch.bool)
    left_out[0, 1] = left_out[1, 0] = left_out[3, 4] = left_out[4, 3] = True
    assert torch.equal(owner.left_out(), left_out)
    # Masks for only some first inputs are those rows of the whole.
    assert torch.equal(owner.own(torch.tensor([3, 1])), owner.own()[[3, 1]])
    assert torch.equal(owner.left_out(slice(1, 3)), left_out[1:3])


def test_row_to_image_and_image_to_row_own_by_image():
    expected = torch.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]], dtype=torch.bool)
    to_image, to_row = BATCH.owner("audio", "image"), BATCH.owner("image", "text")
    assert torch.equal(to_image.own(), expected)
    assert torch.equal(to_row.own(), expected.T)
    assert not to_image.left_out().any() and not to_row.left_out().any()


def test_by_image_owns_every_row_of_the_image():
    rows = torch.arange(5)
    owner = Owner(DATA, "audio", rows, "text", rows, by_image=True)
    assert torch.equal(owner.own(), DATA.caption_images[:5, None] == DATA.caption_images[None, :5])
    assert not owner.left_out().any()


def test_loss_leaves_out_other_rows_of_the_image():
    torch.manual_seed(0)
    first, second = (torch.nn.functional.normalize(torch.randn(5, 4), dim=1) for _ in range(2))
    scores = first @ second.T / 0.1
    # Row 0's softmax runs over rows 0, 2, 3 and 4, not row 1, which is of the same image.
    expected = -scores[0, 0] + scores[0, [0, 2, 3, 4]].logsumexp(dim=0)
    # One way, so row 0's term is the first of the mean; compare by recomputing every row the same way.
    keep = ~BATCH.owner("audio", "text").left_out()
    terms = [-scores[row, row] + scores[row][keep[row]].logsumexp(dim=0) for row in range(5)]
    assert terms[0] == pytest.approx(expected.item())
    loss = contrastive(first, second, BATCH.owner("audio", "text"), 0.1, symmetric=False)
    assert loss.item() == pytest.approx(torch.stack(terms).mean().item(), rel=1e-5)
