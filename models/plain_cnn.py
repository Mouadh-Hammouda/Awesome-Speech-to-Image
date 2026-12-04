import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/plain_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

from common import EMBEDDING_SIZE, IMAGE_SIZE


class ImageEncoderCNN(nn.Module):
    def __init__(self, image_size=IMAGE_SIZE):
        super().__init__()
        self.image_size = image_size
        # Saves GPU memory in training (CHECKPOINT_BLOCKS in the training script).
        self.checkpoint_blocks = False
        self.layers = nn.Sequential(
            # Block 1: 32 channels
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            # Block 2: 64 channels
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            # Block 3: 256 channels
            nn.Conv2d(64, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            # Block 4: 512 channels
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d(2),
            # Global average pooling
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            # MLP head
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1024, EMBEDDING_SIZE),
        )

    def forward(self, images):
        # 8-bit images, 0 - 255 -> Normalize to 0.0 - 1.0
        x = images.float() / 255
        if self.training and self.checkpoint_blocks:
            # 7 layers per segment, so each segment is one block.
            x = checkpoint_sequential(self.layers, len(self.layers) // 7, x, use_reentrant=False)
        else:
            x = self.layers(x)
        return F.normalize(x, dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": "plain CNN, 4 blocks",
            "blocks": "2 x (conv 3x3, batch norm, ReLU), max pool 2x2",
            "convs per block": 2,
            "channels": [32, 64, 256, 512],
            "head": f"global average pooling, MLP 512 -> 1024 (batch norm, ReLU, dropout 0.5) -> {EMBEDDING_SIZE}, L2 norm",
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }


def load_plain(saved):
    model = ImageEncoderCNN(saved.get("image_size", 128))
    model.load_state_dict(saved["model"])
    return model


if __name__ == "__main__":
    from torchsummary import summary

    summary(ImageEncoderCNN(), (3, IMAGE_SIZE, IMAGE_SIZE), device="cpu")
