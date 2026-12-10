"""Image embeddings of a split, as a trained setup's image encoder sees them, cached next to that encoder."""

import torch

from data_processing.dataset import Split


@torch.no_grad()
def embed_split(model, split):
    # Image files and unit embeddings of a split's images: those of the classes the model was trained on, else all of them.
    data = Split(split, model.class_names)
    return data.image_files, model.run.embeddings(model, "image", split, lambda: model.embed_all("image", data))
