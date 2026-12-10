"""The images of each split as a trained image encoder sees them, ranked against a query embedding."""

import torch

from data_processing.dataset import Split


class ImageIndex:
    # A split is embedded (or read from the run's embeddings cache) the first time it is searched or loaded.
    def __init__(self, model):
        self.model = model
        self.splits = {}

    def loaded(self, split):
        return split in self.splits

    @torch.no_grad()
    def load(self, split):
        # The Split of the images the model was trained on (all of them for None), and their unit embeddings.
        if split not in self.splits:
            data = Split(split, self.model.class_names)
            self.splits[split] = data, self.model.run.embeddings(self.model, "image", split, lambda: self.model.embed_all("image", data))
        return self.splits[split]

    @torch.no_grad()
    def search(self, query, split, k):
        # The Split, and the k images closest to a unit query embedding with their cosine scores, best first.
        data, embeddings = self.load(split)
        top_scores, top_images = (embeddings @ query.to(embeddings.device)).topk(min(k, len(embeddings)))
        return data, top_images.tolist(), top_scores.tolist()
