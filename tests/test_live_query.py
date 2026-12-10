"""Model.embed_query on live speech and typed captions through the Modality adapters, with fake encoders, and trim_silence."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import EMBEDDING_SIZE, SAMPLE_RATE
from data_processing.audio_data import log_mel, pad
from data_processing.modality import Text
from models import caption_text_encoder
from models.caption_text_encoder import CaptionTextEncoder, CaptionVectors
from retrieval.speech_retrieval import SILENCE_FRAME_SECONDS, trim_silence
from training import model as model_module
from training.model import Model
from training.setup import Encoder, Setup

BGE_SIZE = 6


class MelEncoder(nn.Module):
    # A unit vector that depends on every mel value and on the lengths, so any difference in the input shows.
    def __init__(self):
        super().__init__()
        self.mix = nn.Linear(2, 4)

    def forward(self, mels, lengths):
        mels = mels.float()
        features = torch.stack([mels.sum(dim=(1, 2)), lengths.float()], dim=1)
        return F.normalize(self.mix(features), dim=-1)


class FakeBgeM3:
    # Stands in for BGE-M3: a caption -> a unit vector set by its length.
    def __init__(self):
        self.captions = []

    def __call__(self, captions):
        self.captions += captions
        return F.normalize(torch.stack([torch.arange(1.0, BGE_SIZE + 1) * len(caption) + torch.arange(BGE_SIZE) ** 2 for caption in captions]), dim=-1)


def build_model(monkeypatch, modality, encoder):
    monkeypatch.setattr(model_module, "build_encoder", lambda architecture: encoder)
    setup = Setup(output=Path("unused"), encoders={modality: Encoder("fake")}, pairs=[], evaluate=[(modality, modality)], epochs=0)
    return Model(setup)


def test_audio_query_embeds_like_the_same_clip_from_a_split(monkeypatch):
    model = build_model(monkeypatch, "audio", MelEncoder())
    audio = torch.randn(SAMPLE_RATE)
    from_split = model.embed("audio", pad([log_mel(audio), log_mel(torch.randn(SAMPLE_RATE // 2))]))[0]
    query = model.embed_query("audio", audio)
    assert torch.allclose(query, from_split, atol=1e-6)
    assert torch.allclose(query.norm(), torch.tensor(1.0))


def test_text_query_is_bge_m3_centred_then_projected(monkeypatch, tmp_path):
    mean = torch.linspace(-0.2, 0.3, BGE_SIZE)
    directions = torch.randn(BGE_SIZE, EMBEDDING_SIZE)
    np.save(tmp_path / "mean.npy", mean.numpy())
    np.save(tmp_path / "pca.npy", directions.numpy())
    monkeypatch.setattr(caption_text_encoder, "MEAN_FILE", tmp_path / "mean.npy")
    monkeypatch.setattr(caption_text_encoder, "PCA_FILE", tmp_path / "pca.npy")
    bge_m3 = FakeBgeM3()
    monkeypatch.setitem(model_module.MODALITIES, "text", Text(CaptionTextEncoder("cpu", bge_m3=bge_m3)))
    model = build_model(monkeypatch, "text", CaptionVectors())

    query = model.embed_query("text", "a dog on a beach").cpu()

    assert bge_m3.captions == ["a dog on a beach"]
    raw = bge_m3(["a dog on a beach"])[0]
    expected = F.normalize(F.normalize(raw - mean, dim=-1) @ directions, dim=-1)
    assert query.shape == (EMBEDDING_SIZE,)
    assert torch.allclose(query, expected, atol=1e-6)
    assert torch.allclose(query.norm(), torch.tensor(1.0))


def test_text_does_not_build_its_caption_encoder_until_a_query():
    assert Text().caption_encoder is None


def test_trim_silence_keeps_the_loud_frames_between_quiet_ends():
    frame = int(SILENCE_FRAME_SECONDS * SAMPLE_RATE)
    audio = torch.cat([torch.full((3 * frame,), 0.001), torch.full((4 * frame,), 0.5), torch.full((2 * frame + 7,), 0.001)])
    trimmed = trim_silence(audio)
    assert len(trimmed) == 4 * frame and torch.all(trimmed == 0.5)


def test_trim_silence_leaves_a_recording_shorter_than_a_frame():
    audio = torch.ones(10)
    assert torch.equal(trim_silence(audio), audio)
