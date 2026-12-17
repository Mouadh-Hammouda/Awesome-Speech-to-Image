import torch.nn as nn
import torch.nn.functional as F

from core.dataset.layout import EMBEDDING_SIZE
from core.dataset.images import IMAGE_SIZE


class ImageEncoderCNN4(nn.Module):
    # Mouadh's image CNN (PR #33): blocks of convs and a linear head, trained from scratch. A setup's Encoder options set the
    # arguments, e.g. {"channels": (32, 64, 128), "dropout": 0.2}; the defaults are his network: 4 blocks of one conv each.
    def __init__(self, image_size=IMAGE_SIZE, channels=(64, 128, 256, 512), convs_per_block=1, dropout=0.0):
        super().__init__()
        self.image_size = image_size
        self.channels, self.convs_per_block, self.dropout = list(channels), convs_per_block, dropout
        layers, previous = [], 3
        for width in channels:
            # One block: convs_per_block x (conv 3x3, batch norm, ReLU), then max pool 2x2.
            for _ in range(convs_per_block):
                layers += [nn.Conv2d(previous, width, 3, padding=1, bias=False), nn.BatchNorm2d(width), nn.ReLU()]
                previous = width
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(previous, EMBEDDING_SIZE),
        )

    def forward(self, images):
        # 8-bit range images, 0 - 255 -> -1.0 - 1.0, as Mouadh normalised them (mean 0.5, std 0.5)
        return F.normalize(self.layers(images.float() / 127.5 - 1), dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": f"Mouadh's CNN, {len(self.channels)} blocks",
            "blocks": f"{self.convs_per_block} x (conv 3x3, batch norm, ReLU), max pool 2x2",
            "convs per block": self.convs_per_block,
            "channels": self.channels,
            "head": f"global average pooling, dropout {self.dropout:g}, linear {self.channels[-1]} -> {EMBEDDING_SIZE}, L2 norm",
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }
