import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/image_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.nn as nn
import torch.nn.functional as F

from common import EMBEDDING_SIZE


def conv_block(in_channels, out_channels):
    return (
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ImageEncoderCNN(nn.Module):
    def __init__(self, num_blocks=7, dropout=0.0):
        super().__init__()
        channels = (3, 16, 32, 64, 128, 256, 512, 1024)[:num_blocks + 1]
        conv_layers = []
        for in_channels, out_channels in zip(channels, channels[1:]):
            conv_layers.extend(conv_block(in_channels, out_channels))

        # Keep layer indices compatible with saved checkpoints.
        self.layers = nn.Sequential(
            *conv_layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels[-1], EMBEDDING_SIZE),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, images):
        # 8-bit images, 0 - 255 -> Normalize to 0.0 - 1.0
        features = self.layers[:-1](images.float() / 255)
        return F.normalize(self.layers[-1](self.dropout(features)), dim=-1)


if __name__ == "__main__":
    from torchsummary import summary
    from common import IMAGE_SIZE

    summary(ImageEncoderCNN(), (3, IMAGE_SIZE, IMAGE_SIZE), device="cpu")
