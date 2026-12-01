import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/image_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import EMBEDDING_SIZE, IMAGE_SIZE

# Dilation of the convolutions in blocks 3 and 4: the spacing of the 3 x 3 filter's inputs. The layers and the parameter count stay the same.
# (1, 1) gives each final feature a window of 46 x 46 pixels of the input, (2, 3) one of 86 x 86.
DILATIONS = (1, 1)
# Output channels of the four convolution blocks; the last one is also the size of the vector that goes into the final linear layer.
# (32, 64, 128, 256) was the first version (455,168 parameters); blocks 3 and 4 are now wider.
CHANNELS = (32, 64, 256, 512)
# Convolutions per block before its max pool (each conv 3x3, batch norm, ReLU); 1 in every run up to plain_cnn_wide.
CONVS_PER_BLOCK = 2
# Head after the average pooling: "mlp" (from plain_cnn_wide_2conv_mlp on) or "linear" (one linear layer, every run before it).
HEAD = "mlp"
# MLP head: linear to twice the last channels, batch norm, ReLU, dropout, linear into the caption space.
MLP_DROPOUT = 0.5


def saved_dilations(checkpoint):
    # The weight shapes don't show the dilation, so checkpoints store it; those from before it existed used (1, 1).
    return tuple(checkpoint.get("dilations", (1, 1)))


def saved_channels(checkpoint):
    # The channels are the output sizes of the convolution weights (the only 4-dimensional ones), so older, narrower checkpoints still load.
    sizes = [value.shape[0] for value in checkpoint["model"].values() if value.ndim == 4]
    return tuple(sizes[::checkpoint.get("convs_per_block", 1)])


def load_saved(checkpoint):
    # The model a checkpoint was trained as: its dilations, channels, input size, convs per block and head, with its weights.
    if checkpoint.get("arch") == "resnet":
        raise ValueError("A ResNet-style checkpoint: load it from the ResNet branch.")
    model = ImageEncoderCNN(saved_dilations(checkpoint), saved_channels(checkpoint), checkpoint.get("image_size", 128), checkpoint.get("convs_per_block", 1), checkpoint.get("head", "linear"))
    model.load_state_dict(checkpoint["model"])
    return model


class ImageEncoderCNN(nn.Module):
    # A plain CNN: four convolution blocks that each halve the image, average pooling, and a linear or MLP head into the caption space.
    arch = "plain"

    def __init__(self, dilations=DILATIONS, channels=CHANNELS, image_size=IMAGE_SIZE, convs_per_block=CONVS_PER_BLOCK, head=HEAD):
        super().__init__()
        # Not a weight: the side in pixels the model is trained, evaluated and searched at.
        self.image_size = image_size
        self.dilations, self.channels, self.convs_per_block, self.head_type = tuple(dilations), tuple(channels), convs_per_block, head
        layers, inputs = [], 3
        for outputs, dilation in zip(channels, (1, 1, *dilations)):
            for _ in range(convs_per_block):
                layers += [nn.Conv2d(inputs, outputs, 3, padding=dilation, dilation=dilation), nn.BatchNorm2d(outputs), nn.ReLU()]
                inputs = outputs
            layers.append(nn.MaxPool2d(2))
        # No activation after the last linear layer: the centred caption vectors have negative values too.
        self.layers = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), *head_layers(head, inputs))

    def architecture(self):
        # What a run folder's run_config.json records about the network.
        return {
            "name": "plain CNN, 4 blocks",
            "blocks": f"{self.convs_per_block} x (conv 3x3, batch norm, ReLU), max pool 2x2",
            "convs per block": self.convs_per_block,
            "channels": list(self.channels),
            "dilations (blocks 3, 4)": list(self.dilations),
            "head": self.head_text(),
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }

    def head_text(self):
        return head_text(self.head_type, self.channels[-1])

    def forward(self, images):
        # Images are 0 - 255 (8-bit, or float after resizing and augmentation) -> Normalize to 0.0 - 1.0
        return F.normalize(self.layers(images.float() / 255), dim=-1)


def head_layers(head, inputs):
    # "linear": one linear layer into the caption space; "mlp": linear to twice the channels, batch norm, ReLU, dropout, then linear.
    if head == "mlp":
        return [nn.Linear(inputs, 2 * inputs), nn.BatchNorm1d(2 * inputs), nn.ReLU(), nn.Dropout(MLP_DROPOUT), nn.Linear(2 * inputs, EMBEDDING_SIZE)]
    return [nn.Linear(inputs, EMBEDDING_SIZE)]


def head_text(head, inputs):
    if head == "mlp":
        return f"global average pooling, MLP {inputs} -> {2 * inputs} (batch norm, ReLU, dropout {MLP_DROPOUT}) -> {EMBEDDING_SIZE}, L2 norm"
    return f"global average pooling, linear {inputs} -> {EMBEDDING_SIZE}, L2 norm"


if __name__ == "__main__":
    model = ImageEncoderCNN()
    images = torch.randint(0, 256, (8, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8)
    print("Image CNN")
    print(f"  input       {tuple(images.shape[1:])}")
    print(f"  output      {tuple(model(images).shape[1:])}")
    print(f"  dilations   {DILATIONS}")
    print(f"  channels    {CHANNELS}")
    print(f"  convs/block {CONVS_PER_BLOCK}")
    print(f"  head        {HEAD}")
    print(f"  parameters  {sum(p.numel() for p in model.parameters()):,}")
