import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint_sequential

from core.dataset.layout import EMBEDDING_SIZE
from core.dataset.images import IMAGE_SIZE


class ImageEncoderCNN(nn.Module):
    # A setup's Encoder options set the arguments, e.g. {"channels": (32, 64, 128), "head": 512}; the defaults are the original
    # network, with the same layer names, so its saved models still load.
    def __init__(self, image_size=IMAGE_SIZE, channels=(32, 64, 256, 512), convs_per_block=2, head=1024, dropout=0.5):
        super().__init__()
        self.image_size = image_size
        self.channels, self.convs_per_block, self.head, self.dropout = list(channels), convs_per_block, head, dropout
        # Saves GPU memory in training (CHECKPOINT_BLOCKS in the training script).
        self.checkpoint_blocks = False
        layers, previous = [], 3
        for width in channels:
            # One block: convs_per_block x (conv 3x3, batch norm, ReLU), then max pool 2x2.
            for _ in range(convs_per_block):
                layers += [nn.Conv2d(previous, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU()]
                previous = width
            layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(
            *layers,
            # Global average pooling
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            # MLP head
            nn.Linear(previous, head), nn.BatchNorm1d(head), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head, EMBEDDING_SIZE),
        )

    def forward(self, images):
        # 8-bit images, 0 - 255 -> Normalize to 0.0 - 1.0
        x = images.float() / 255
        if self.training and self.checkpoint_blocks:
            # One segment per block's worth of layers.
            x = checkpoint_sequential(self.layers, len(self.layers) // (3 * self.convs_per_block + 1), x, use_reentrant=False)
        else:
            x = self.layers(x)
        return F.normalize(x, dim=-1)

    def architecture(self):
        # What run_config.json records about the network.
        return {
            "name": f"plain CNN, {len(self.channels)} blocks",
            "blocks": f"{self.convs_per_block} x (conv 3x3, batch norm, ReLU), max pool 2x2",
            "convs per block": self.convs_per_block,
            "channels": self.channels,
            "head": f"global average pooling, MLP {self.channels[-1]} -> {self.head} (batch norm, ReLU, dropout {self.dropout:g}) -> {EMBEDDING_SIZE}, L2 norm",
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }
