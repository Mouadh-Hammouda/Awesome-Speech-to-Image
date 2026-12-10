"""The image, audio and text adapters, and Model.embed_all through them, with tiny fake encoders and a fake Split."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import IMAGE_SIZE
from data_processing.audio_data import N_MELS
from data_processing.modality import MODALITIES
from training import model as model_module
from training.model import Model
from training.setup import Encoder, Setup

# Clip i is LENGTHS[i] frames long and filled with i, so an embedding says which clip it came from.
LENGTHS = [5, 2, 7, 3, 1]


class FakeSplit:
    def __init__(self):
        self.captions = torch.arange(12.0).view(4, 3)
        self.embedded_lengths = []

    def clips(self, rows):
        return [torch.full((LENGTHS[row], N_MELS), float(row), dtype=torch.float16) for row in rows.tolist()]

    def clip_lengths(self, rows):
        return torch.tensor(LENGTHS)[rows].numpy()

    def count(self, modality):
        return len(LENGTHS)

    def inputs(self, modality, indices):
        return MODALITIES[modality].load(self, indices)


class ClipEncoder(nn.Module):
    # Embeds a clip as (its fill value, its length), and notes the lengths of each batch it sees.
    def __init__(self, data):
        super().__init__()
        self.data = data

    def forward(self, mels, lengths):
        self.data.embedded_lengths.append(lengths.tolist())
        return torch.stack([mels[:, 0, 0].float(), lengths.float()], dim=1)


class Columns(nn.Module):
    # An encoder whose output changes when the image is mirrored: the sum of each image's leftmost column per channel.
    def forward(self, images):
        return images[..., 0].sum(dim=-1)


def test_audio_and_text_come_one_per_row_and_images_one_per_image():
    assert MODALITIES["audio"].per_row and MODALITIES["text"].per_row
    assert not MODALITIES["image"].per_row


def test_text_passes_the_stored_vectors_straight_to_the_encoder():
    text, data = MODALITIES["text"], FakeSplit()
    vectors = text.prepare(text.load(data, torch.tensor([2, 0])))
    assert torch.equal(vectors, data.captions[[2, 0]])
    assert torch.equal(text.encode(nn.Identity(), vectors, training=False), vectors)


def test_image_eval_embedding_averages_the_image_and_its_mirror():
    image = MODALITIES["image"]
    images = image.prepare(torch.randint(0, 256, (2, 3, 8, 8), dtype=torch.uint8))
    assert images.shape == (2, 3, IMAGE_SIZE, IMAGE_SIZE) and images.is_floating_point()
    encoder = Columns()
    expected = F.normalize(encoder(images) + encoder(images.flip(-1)), dim=-1)
    assert torch.allclose(image.encode(encoder, images, training=False), expected)
    assert torch.equal(image.encode(encoder, images, training=True), encoder(images))


def test_audio_moves_both_mels_and_lengths():
    mels, lengths = MODALITIES["audio"].to(MODALITIES["audio"].load(FakeSplit(), torch.tensor([0, 1])), "cpu")
    assert mels.shape == (2, N_MELS, 5) and lengths.tolist() == [5, 2]


def test_audio_is_embedded_shortest_first_and_returned_in_input_order(monkeypatch):
    data = FakeSplit()
    monkeypatch.setattr(model_module, "build_encoder", lambda architecture: ClipEncoder(data))
    monkeypatch.setattr(model_module, "EVAL_BATCH_SIZE", 2)
    setup = Setup(output=Path("unused"), encoders={"audio": Encoder("fake")}, pairs=[], evaluate=[("audio", "audio")], epochs=0)
    indices = torch.tensor([0, 2, 4, 1])
    embeddings = Model(setup).embed_all("audio", data, indices).cpu()
    assert data.embedded_lengths == [[1, 2], [5, 7]]
    assert embeddings.tolist() == [[float(row), float(LENGTHS[row])] for row in indices.tolist()]
