"""Image resizing for evaluation and search; training augmentation is in augmentations.py."""

import torch
import torch.nn.functional as F

# Side of the square images the image CNNs take.
IMAGE_SIZE = 128


def fast_layout(images):
    # channels_last speeds up convolutions on CUDA but makes their backward pass about twice as slow on MPS.
    return images.contiguous(memory_format=torch.channels_last if images.device.type == "cuda" else torch.contiguous_format)


def resize(images, size=IMAGE_SIZE):
    # For evaluation and search: interpolated as augment does for an uncropped image.
    images = F.interpolate(images.float(), size=size, mode="bilinear", align_corners=False)
    return fast_layout(images)
