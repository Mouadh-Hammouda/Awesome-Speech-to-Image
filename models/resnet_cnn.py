import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/resnet_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from common import EMBEDDING_SIZE, IMAGE_SIZE


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride, drop_path):
        super().__init__()
        self.drop_path = drop_path
        self.conv1 = nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False), nn.BatchNorm2d(outputs))
        self.conv2 = nn.Sequential(nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False), nn.BatchNorm2d(outputs))
        # The shortcut must match the size of the output.
        if stride == 1 and inputs == outputs:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.AvgPool2d(stride), nn.Conv2d(inputs, outputs, 1, bias=False), nn.BatchNorm2d(outputs))

    def forward(self, x):
        residual = self.conv2(F.relu(self.conv1(x)))
        if self.training:
            # Drop path: skips the block for some images and rescales the others.
            keep = 1 - self.drop_path
            residual = residual * (torch.rand(len(x), 1, 1, 1, device=x.device) < keep).to(residual.dtype) / keep
        return F.relu(residual + self.shortcut(x))


class ResNetEncoder(nn.Module):
    def __init__(self, image_size=IMAGE_SIZE):
        super().__init__()
        self.image_size = image_size
        # Saves GPU memory in training (CHECKPOINT_BLOCKS in the training script).
        self.checkpoint_blocks = False
        # ImageNet mean and std of the input.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        # Stem: 32 channels
        self.stem = nn.Sequential(
            nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32)), nn.ReLU(),
            nn.Sequential(nn.Conv2d(32, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32)), nn.ReLU(),
        )
        # ResidualBlock(inputs, outputs, stride, drop path)
        self.blocks = nn.Sequential(
            # Stage 1: 80 channels
            ResidualBlock(32, 80, 2, 0.0125), ResidualBlock(80, 80, 1, 0.025),
            # Stage 2: 160 channels
            ResidualBlock(80, 160, 2, 0.0375), ResidualBlock(160, 160, 1, 0.05),
            # Stage 3: 320 channels
            ResidualBlock(160, 320, 2, 0.0625), ResidualBlock(320, 320, 1, 0.075),
            # Stage 4: 640 channels
            ResidualBlock(320, 640, 2, 0.0875), ResidualBlock(640, 640, 1, 0.1),
        )
        # MLP head
        self.head = nn.Sequential(
            nn.Linear(640, 1280), nn.BatchNorm1d(1280), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(1280, EMBEDDING_SIZE),
        )
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if isinstance(module, ResidualBlock):
                # Every block starts as the identity.
                nn.init.zeros_(module.conv2[1].weight)

    def forward(self, images):
        # 8-bit images, 0 - 255 -> 0.0 - 1.0, then ImageNet scaling.
        x = (images.float() / 255 - self.mean) / self.std
        if self.training and self.checkpoint_blocks:
            x = checkpoint(self.stem, x, use_reentrant=False)
            for block in self.blocks:
                x = checkpoint(block, x, use_reentrant=False)
        else:
            x = self.blocks(self.stem(x))
        # Global average pooling, then the head.
        return F.normalize(self.head(x.mean(dim=(2, 3))), dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": "ResNet-style, 4 stages x 2 residual blocks",
            "blocks": "stem 2 x (conv 3x3, BN, ReLU), first stride 2; residual block: conv 3x3, BN, ReLU, conv 3x3, BN + shortcut, ReLU",
            "channels": [80, 160, 320, 640],
            "drop path": 0.1,
            "head": f"global average pooling, MLP 640 -> 1280 (batch norm, ReLU, dropout 0.5) -> {EMBEDDING_SIZE}, L2 norm",
            "input scaling": "ImageNet mean and std",
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }


def load_resnet(saved):
    model = ResNetEncoder(saved.get("image_size", 128))
    model.load_state_dict(saved["model"])
    return model


if __name__ == "__main__":
    from torchsummary import summary

    summary(ResNetEncoder(), (3, IMAGE_SIZE, IMAGE_SIZE), device="cpu")
