"""Training augmentations, applied to a batch on the device; a setup's Encoder names one as its augment."""

import math

import torch
import torch.nn.functional as F

from core.dataset.audio import N_MELS
from core.dataset.images import IMAGE_SIZE, fast_layout

# Images
# A crop keeps at least half the image: captions describe the whole scene, and a smaller crop can cut away what they name.
MIN_CROP_AREA = 0.5
GRAYSCALE_PROBABILITY = 0.1
ERASE_PROBABILITY = 0.25
ERASE_AREA = (0.02, 0.25)
JITTER = 0.2
GRAY_WEIGHTS = (0.299, 0.587, 0.114)


def augment_images(images, size=IMAGE_SIZE):
    # uint8 images in, float (0 - 255) size x size out on the same device, with random values drawn per image.
    images = random_resized_crop_and_flip(images, MIN_CROP_AREA, size)
    images = colour_jitter(images)
    images = random_grayscale(images, GRAYSCALE_PROBABILITY)
    images = random_erase(images, ERASE_PROBABILITY, ERASE_AREA)
    return fast_layout(images)


# Speech
# Random speed change of up to this share in training.
SPEED = 0.1
# SpecAugment: number and width of the blanked bands.
FREQUENCY_MASKS, FREQUENCY_WIDTH = 2, 12
TIME_MASKS, TIME_WIDTH = 2, 40


def change_speed(mels, lengths, speed=SPEED):
    # Stretches each clip of a padded batch in time by its own random factor, then pads the batch again.
    factors = torch.empty(len(lengths)).uniform_(1 - speed, 1 + speed)
    new_lengths = (lengths.cpu() / factors).round().long().clamp(min=8)
    stretched = torch.zeros(len(mels), N_MELS, int(new_lengths.max()), device=mels.device)
    for index, (length, new_length) in enumerate(zip(lengths.tolist(), new_lengths.tolist())):
        stretched[index, :, :new_length] = F.interpolate(mels[index:index + 1, :, :length].float(), size=new_length, mode="linear", align_corners=False)[0]
    return stretched, new_lengths.to(mels.device)


def random_bands(size, extents, count, max_width):
    # (batch, size) booleans with `count` random bands per row, each inside that row's first `extents` positions.
    batch, device = len(extents), extents.device
    positions = torch.arange(size, device=device)[None]
    bands = torch.zeros(batch, size, dtype=torch.bool, device=device)
    limit = (extents // 5).clamp(max=max_width)
    for _ in range(count):
        width = (torch.rand(batch, device=device) * (limit + 1)).long()
        start = (torch.rand(batch, device=device) * (extents - width)).long()
        bands |= (positions >= start[:, None]) & (positions < (start + width)[:, None])
    return bands


def spec_augment(mels, lengths):
    # Blanks random frequency and time bands of a padded batch with each clip's mean.
    mels = mels.float()
    steps = mels.shape[-1]
    valid = torch.arange(steps, device=mels.device)[None] < lengths[:, None]
    mean = (mels * valid[:, None]).sum(dim=(1, 2)) / (lengths * N_MELS)
    frequency = random_bands(N_MELS, torch.full_like(lengths, N_MELS), FREQUENCY_MASKS, FREQUENCY_WIDTH)
    time = random_bands(steps, lengths, TIME_MASKS, TIME_WIDTH)
    return torch.where(frequency[:, :, None] | time[:, None, :], mean[:, None, None], mels)


def augment_speech(inputs):
    # A training batch's (mels, lengths) on the device: random speed change, then SpecAugment.
    mels, lengths = change_speed(*inputs)
    return spec_augment(mels, lengths), lengths


# Image helpers
def random_resized_crop_and_flip(images, min_area, size):
    batch, device = len(images), images.device
    area = torch.empty(batch, device=device).uniform_(min_area, 1.0)
    aspect = torch.exp(torch.empty(batch, device=device).uniform_(math.log(3 / 4), math.log(4 / 3)))
    scale_x = (area * aspect).sqrt().clamp(max=1.0)
    scale_y = (area / aspect).sqrt().clamp(max=1.0)
    flip = torch.where(torch.rand(batch, device=device) < 0.5, -1.0, 1.0)
    # Each row is the 2x3 affine map from output to input coordinates (both span -1 to 1): scale, flip, and a shift that keeps the crop inside the image.
    theta = torch.zeros(batch, 2, 3, device=device)
    theta[:, 0, 0] = scale_x * flip
    theta[:, 1, 1] = scale_y
    theta[:, 0, 2] = (torch.rand(batch, device=device) * 2 - 1) * (1 - scale_x)
    theta[:, 1, 2] = (torch.rand(batch, device=device) * 2 - 1) * (1 - scale_y)
    grid = F.affine_grid(theta, (batch, 3, size, size), align_corners=False)
    return F.grid_sample(images.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def grayscale(images):
    return (images * images.new_tensor(GRAY_WEIGHTS).view(1, 3, 1, 1)).sum(1, keepdim=True)


def colour_jitter(images):
    brightness, contrast, saturation = torch.empty(3, len(images), 1, 1, 1, device=images.device).uniform_(1 - JITTER, 1 + JITTER)
    images = images * brightness
    mean = images.mean(dim=(1, 2, 3), keepdim=True)
    images = (images - mean) * contrast + mean
    gray = grayscale(images)
    return ((images - gray) * saturation + gray).clamp(0, 255)


def random_grayscale(images, probability):
    chosen = torch.rand(len(images), 1, 1, 1, device=images.device) < probability
    return torch.where(chosen, grayscale(images).expand_as(images), images)


def random_boxes(heights, widths, size):
    batch, device = len(heights), heights.device
    top = (torch.rand(batch, device=device) * (size - heights))[:, None, None]
    left = (torch.rand(batch, device=device) * (size - widths))[:, None, None]
    rows = torch.arange(size, device=device)[None, :, None]
    columns = torch.arange(size, device=device)[None, None, :]
    return (rows >= top) & (rows < top + heights[:, None, None]) & (columns >= left) & (columns < left + widths[:, None, None])


def random_erase(images, probability, area_range):
    batch, size, device = len(images), images.shape[-1], images.device
    area = torch.empty(batch, device=device).uniform_(*area_range)
    aspect = torch.exp(torch.empty(batch, device=device).uniform_(math.log(1 / 3), math.log(3)))
    heights = (area / aspect).sqrt().clamp(max=1.0) * size
    widths = (area * aspect).sqrt().clamp(max=1.0) * size
    erase = random_boxes(heights, widths, size) & (torch.rand(batch, 1, 1, device=device) < probability)
    return torch.where(erase[:, None], images.mean(dim=(2, 3), keepdim=True), images)
