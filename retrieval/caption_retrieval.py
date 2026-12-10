"""Image embeddings of a split, as a trained setup's image encoder sees them, cached next to that encoder."""

from retrieval.image_index import ImageIndex


def embed_split(model, split):
    # Image files and unit embeddings of a split's images: those of the classes the model was trained on, else all of them.
    data, embeddings = ImageIndex(model).load(split)
    return data.image_files, embeddings
