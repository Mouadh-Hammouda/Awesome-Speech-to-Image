"""Image embeddings of a split, as a trained setup's image encoder sees them, cached next to that encoder."""

import torch

from common import class_suffix
from data_processing.dataset import Split
from training.model import device


@torch.no_grad()
def embed_split(model, split):
    # Image files and unit embeddings of a split's images: those of the classes the model was trained on, else all of them.
    data = Split(split, model.class_names)
    source = model.sources["image"]
    suffix = "" if model.class_names is None else f"_{class_suffix(model.class_names)}"
    embeddings_file = source.parent / f"{split}_image_embeddings{suffix}.pt"
    # Saved embeddings are out of date once the encoder has been retrained.
    if embeddings_file.exists() and embeddings_file.stat().st_mtime > source.stat().st_mtime:
        image_embeddings = torch.load(embeddings_file, map_location=device)
    else:
        image_embeddings = model.embed_all("image", data)
        torch.save(image_embeddings.cpu(), embeddings_file)
    return data.image_files, image_embeddings
