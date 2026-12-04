"""Loads a saved image CNN of either kind, for evaluation and search."""

from models.plain_cnn import ImageEncoderCNN, load_plain
from models.resnet_cnn import ResNetEncoder, load_resnet


def load_saved(checkpoint):
    return load_resnet(checkpoint) if checkpoint.get("arch") == "resnet" else load_plain(checkpoint)
