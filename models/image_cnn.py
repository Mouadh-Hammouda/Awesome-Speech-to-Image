import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 models/image_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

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
# ResNet-style CNN (--arch resnet): the body of the earlier ResNet runs (hard_targets), under the plain CNN's input, head and caption space.
RESNET_WIDTHS = (80, 160, 320, 640)
RESNET_STEM_WIDTH = 32
# The chance of skipping a residual block rises linearly to this over the network (0.1 in hard_targets).
RESNET_DROP_PATH = 0.1
# Input scaling "imagenet" (as the first ResNet runs): subtract the ImageNet mean and divide by its std instead of only dividing by 255.
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def saved_dilations(checkpoint):
    # The weight shapes don't show the dilation, so checkpoints store it; those from before it existed used (1, 1).
    return tuple(checkpoint.get("dilations", (1, 1)))


def saved_channels(checkpoint):
    # The channels are the output sizes of the convolution weights (the only 4-dimensional ones), so older, narrower checkpoints still load.
    sizes = [value.shape[0] for value in checkpoint["model"].values() if value.ndim == 4]
    return tuple(sizes[::checkpoint.get("convs_per_block", 1)])


def load_saved(checkpoint):
    # The model a checkpoint was trained as: its architecture, dilations, channels, input size, convs per block and head, with its weights.
    if checkpoint.get("arch") == "resnet":
        model = ResNetEncoder(checkpoint.get("image_size", 128), head=checkpoint.get("head") or "linear", input_scaling=checkpoint.get("input_scaling", "unit"))
        model.load_state_dict(checkpoint["model"])
        return model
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


def conv_bn(in_channels, out_channels, stride=1):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False), nn.BatchNorm2d(out_channels))


class ResidualBlock(nn.Module):
    # conv 3x3, BN, ReLU, conv 3x3, BN, plus a shortcut (average pool and 1x1 conv when the size changes), then ReLU.
    def __init__(self, in_channels, out_channels, stride, drop_path=0.0):
        super().__init__()
        self.drop_path = drop_path
        self.conv1 = conv_bn(in_channels, out_channels, stride)
        self.conv2 = conv_bn(out_channels, out_channels)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(nn.AvgPool2d(stride) if stride != 1 else nn.Identity(), nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels))

    def forward(self, x):
        residual = self.conv2(F.relu(self.conv1(x)))
        if self.training and self.drop_path:
            # Drop path: skips the whole block for some images, rescaling the kept ones.
            keep = 1 - self.drop_path
            residual = residual * (torch.rand(len(x), 1, 1, 1, device=x.device) < keep).to(residual.dtype) / keep
        return F.relu(residual + self.shortcut(x))


class ResNetEncoder(nn.Module):
    # A ResNet-style CNN: stem, four stages of two residual blocks (the first of each stage halves the image), average pooling, one linear layer.
    arch = "resnet"

    def __init__(self, image_size=IMAGE_SIZE, widths=RESNET_WIDTHS, drop_path=RESNET_DROP_PATH, head="linear", input_scaling="unit"):
        super().__init__()
        self.image_size, self.channels, self.drop_path, self.head_type, self.input_scaling = image_size, tuple(widths), drop_path, head, input_scaling
        # Memory only, not a model setting: the backward pass reruns each block instead of storing its activations.
        self.checkpoint_blocks = False
        mean, std = (IMAGENET_MEAN, IMAGENET_STD) if input_scaling == "imagenet" else ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        # Plain-CNN settings that don't apply here.
        self.dilations = self.convs_per_block = None
        self.stem = nn.Sequential(conv_bn(3, RESNET_STEM_WIDTH, stride=2), nn.ReLU(), conv_bn(RESNET_STEM_WIDTH, RESNET_STEM_WIDTH), nn.ReLU())
        blocks, channels = [], RESNET_STEM_WIDTH
        for width in widths:
            for index in range(2):
                blocks.append(ResidualBlock(channels, width, stride=2 if index == 0 else 1, drop_path=drop_path * (len(blocks) + 1) / (2 * len(widths))))
                channels = width
        self.blocks = nn.Sequential(*blocks)
        layers = head_layers(head, channels)
        # A single linear layer stays a bare module, so the earlier checkpoints' weight names still match.
        self.head = layers[0] if len(layers) == 1 else nn.Sequential(*layers)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if isinstance(module, ResidualBlock):
                # Every block starts as the identity.
                nn.init.zeros_(module.conv2[1].weight)

    def architecture(self):
        return {
            "name": "ResNet-style, 4 stages x 2 residual blocks",
            "blocks": "stem 2 x (conv 3x3, BN, ReLU), first stride 2; residual block: conv 3x3, BN, ReLU, conv 3x3, BN + shortcut, ReLU",
            "channels": list(self.channels),
            "drop path": self.drop_path,
            "head": head_text(self.head_type, self.channels[-1]),
            "input scaling": "ImageNet mean and std" if self.input_scaling == "imagenet" else "0-255 -> 0-1",
            "input": f"{self.image_size} x {self.image_size}",
            "output": EMBEDDING_SIZE,
            "parameters": sum(p.numel() for p in self.parameters()),
        }

    def forward(self, images):
        # 0 - 255 -> 0.0 - 1.0, then (for "imagenet") the ImageNet mean and std.
        x = (images.float() / 255 - self.mean) / self.std
        if self.training and self.checkpoint_blocks:
            # The backward pass reruns each block, replaying its drop-path choices.
            x = checkpoint(self.stem, x, use_reentrant=False)
            for block in self.blocks:
                x = checkpoint(block, x, use_reentrant=False)
        else:
            x = self.blocks(self.stem(x))
        return F.normalize(self.head(x.mean(dim=(2, 3))), dim=-1)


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
