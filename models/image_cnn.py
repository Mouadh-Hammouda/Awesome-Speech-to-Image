"""Loads a saved image CNN, for evaluation and search."""

from models.plain_cnn import load_plain


def load_saved(checkpoint):
    return load_plain(checkpoint)
