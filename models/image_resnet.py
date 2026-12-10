import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/image_resnet.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.nn as nn
import torch.nn.functional as F

from common import EMBEDDING_SIZE, IMAGE_SIZE


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        # Starts every block as the identity, which makes a deep network easier to train from scratch.
        nn.init.zeros_(self.layers[-1].weight)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, features):
        return F.relu(self.layers(features) + self.shortcut(features))


class ImageEncoderResNet(nn.Module):
    # A residual CNN with 8 blocks (17 convolutions on the main path), trained from scratch.
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            ResidualBlock(64, 64, 1),
            ResidualBlock(64, 64, 1),
            ResidualBlock(64, 128, 2),
            ResidualBlock(128, 128, 1),
            ResidualBlock(128, 256, 2),
            ResidualBlock(256, 256, 1),
            ResidualBlock(256, 512, 2),
            ResidualBlock(512, 512, 1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(512, EMBEDDING_SIZE),
        )

    def forward(self, images):
        # 8-bit range images, 0 - 255 -> Normalize to 0.0 - 1.0
        return F.normalize(self.layers(images.float() / 255), dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": "residual CNN, 8 blocks",
            "channels": [64, 64, 128, 128, 256, 256, 512, 512],
            "head": f"global average pooling, dropout 0.2, linear 512 -> {EMBEDDING_SIZE}, L2 norm",
            "input": f"{IMAGE_SIZE} x {IMAGE_SIZE}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }


if __name__ == "__main__":
    from torchsummary import summary

    summary(ImageEncoderResNet(), (3, IMAGE_SIZE, IMAGE_SIZE), device="cpu")
