import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/audio_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import EMBEDDING_SIZE, N_MELS


def normalise(mels, lengths):
    # Per clip: remove each mel band's mean, then scale to unit spread; padding stays 0.
    mels = mels.float()
    valid = (torch.arange(mels.shape[-1], device=mels.device)[None] < lengths[:, None])[:, None]
    mean = (mels * valid).sum(dim=2, keepdim=True) / lengths[:, None, None]
    centred = (mels - mean) * valid
    spread = (centred.pow(2).sum(dim=(1, 2), keepdim=True) / (lengths[:, None, None] * mels.shape[1])).sqrt()
    return centred / (spread + 1e-5)


class AudioEncoderCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            # Block 1: 256 channels
            nn.Conv1d(N_MELS, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2),
            # Block 2: 256 channels
            nn.Conv1d(256, 256, 5, padding=2), nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2),
            # Block 3: 384 channels
            nn.Conv1d(256, 384, 5, padding=2), nn.BatchNorm1d(384), nn.ReLU(), nn.MaxPool1d(2),
            # Block 4: 512 channels
            nn.Conv1d(384, 512, 5, padding=2), nn.BatchNorm1d(512), nn.ReLU(),
            # Block 5: 512 channels, dilated
            nn.Conv1d(512, 512, 5, padding=4, dilation=2), nn.BatchNorm1d(512), nn.ReLU(),
        )
        # Attention pooling: one score per frame.
        self.attention = nn.Conv1d(512, 1, 1)
        self.output = nn.Linear(512, EMBEDDING_SIZE)

    def forward(self, mels, lengths):
        # mels (batch, N_MELS, frames) padded with zeros -> vectors of length 1.
        features = self.layers(normalise(mels, lengths))
        # The three max pools shorten time by 8; padded frames get no attention.
        frames = (lengths // 8).clamp(min=1)
        valid = torch.arange(features.shape[-1], device=features.device)[None] < frames[:, None]
        weights = self.attention(features).squeeze(1).float().masked_fill(~valid, float("-inf")).softmax(dim=1)
        pooled = (features.float() * weights[:, None]).sum(dim=2)
        return F.normalize(self.output(pooled.to(features.dtype)), dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": "audio CNN, 5 convolution blocks over time",
            "blocks": "conv 5, batch norm, ReLU; max pool 2 after blocks 1-3; dilation 2 in block 5",
            "channels": [256, 256, 384, 512, 512],
            "head": f"attention pooling, linear 512 -> {EMBEDDING_SIZE}, L2 norm",
            "input": f"{N_MELS} mel bands x frames",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }


if __name__ == "__main__":
    from torchsummary import summary

    class OneInput(nn.Module):
        # summary passes one input, so the lengths are filled in here.
        def __init__(self):
            super().__init__()
            self.model = AudioEncoderCNN()

        def forward(self, mels):
            return self.model(mels, torch.full((len(mels),), mels.shape[-1]))

    # 300 frames = about 3 s of speech.
    summary(OneInput(), (N_MELS, 300), device="cpu")
