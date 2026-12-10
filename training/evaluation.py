"""How well a search finds each query's own targets, by one rule and one chunked scoring, for training and the tools."""

from functools import cached_property

import torch

from common import CLASSES
from data_processing.modality import MODALITIES

RECALL_KS = (1, 5, 10)
PRECISION_K = 10
# People are in too many images to be informative.
NOT_AVERAGED = {"PEOPLE"}
# Queries are scored against all targets this many at a time, so 10,000 x 10,000 score matrices never sit in memory at once.
CHUNK_SIZE = 2048
CLASS_NAMES = list(CLASSES)


def search_name(search):
    return "->".join(search)


def indices_of(data, modality, image_count):
    # The inputs of a modality that belong to the first image_count images (all when None).
    if image_count is None:
        return torch.arange(data.count(modality))
    return (data.image_of(modality) < image_count).nonzero().squeeze(1)


def embed(model, data, modalities, image_count=None):
    # The embeddings of each modality's inputs of the first image_count images, for every Search over them.
    return {modality: model.embed_all(modality, data, indices_of(data, modality, image_count)) for modality in dict.fromkeys(modalities)}


class Search:
    # query -> target on a Split, from the embeddings of embed with the same image_count.
    # A query's own target is the exact row when both are rows (the caption a recording is a reading of), else its image.
    # by_image judges a row -> row search by image instead: any caption of the clip's photo is its own.
    def __init__(self, data, embeddings, query, target, image_count=None, by_image=False):
        self.queries, self.targets = embeddings[query], embeddings[target]
        device = self.queries.device
        query_indices, target_indices = indices_of(data, query, image_count), indices_of(data, target, image_count)
        query_images, target_images = data.image_of(query)[query_indices].to(device), data.image_of(target)[target_indices].to(device)
        by_row = MODALITIES[query].per_row and MODALITIES[target].per_row and not by_image
        self.query_own = query_indices.to(device) if by_row else query_images
        self.target_own = target_indices.to(device) if by_row else target_images
        classes, main_classes = data.image_classes.to(device), data.image_main_classes.to(device)
        self.query_classes, self.target_classes = classes[query_images], classes[target_images]
        self.query_main_classes, self.target_main_classes = main_classes[query_images], main_classes[target_images]

    def scores(self, queries):
        # The cosine of the queries at these positions (a slice or index tensor) to every target.
        return self.queries[queries] @ self.targets.T

    def is_own(self, queries):
        return self.query_own[queries, None] == self.target_own[None, :]

    @cached_property
    def _ranked(self):
        # Per query: the rank of its best own target (1 when nothing scores higher), the cosine to it,
        # the mean cosine to every other target, and its top PRECISION_K targets.
        chunks = []
        for start in range(0, len(self.queries), CHUNK_SIZE):
            queries = slice(start, start + CHUNK_SIZE)
            scores, is_own = self.scores(queries), self.is_own(queries)
            own = scores.masked_fill(~is_own, float("-inf")).max(dim=1).values
            other = scores.masked_fill(is_own, 0).sum(dim=1) / (~is_own).sum(dim=1).clamp(min=1)
            rank = (scores > own[:, None]).sum(dim=1) + 1
            top = scores.topk(min(PRECISION_K, scores.shape[1]), dim=1).indices
            chunks.append((rank, own, other, top))
        return [torch.cat(values) for values in zip(*chunks)]

    def ranks(self):
        return self._ranked[0]

    def metrics(self, per_class=False):
        # Recall and precision in percent. Class P@K is, per class, the share of its queries' top PRECISION_K targets
        # that have the class too, averaged over the classes. per_class adds each class's queries, R@1, P@K and lift
        # (P@K over the share of targets with the class, i.e. over chance), and the average lift.
        rank, own, other, top = self._ranked
        metrics = {f"R@{k}": 100.0 * (rank <= k).float().mean().item() for k in RECALL_KS}
        metrics.update({"MRR": (1.0 / rank).mean().item(), "median rank": rank.float().median().item(), "own cos": own.mean().item(), "other cos": other.mean().item()})
        top_share = self.target_classes[top].float().mean(dim=1)
        precisions, lifts = [], []
        for index, name in enumerate(CLASS_NAMES):
            queries = self.query_classes[:, index]
            if not queries.any():
                continue
            precision = top_share[queries, index].mean().item()
            averaged = name not in NOT_AVERAGED
            if averaged:
                precisions.append(precision)
            if per_class:
                lift = precision / self.target_classes[:, index].float().mean().item()
                if averaged:
                    lifts.append(lift)
                metrics.update({f"{name} queries": int(queries.sum()), f"{name} R@1": 100.0 * (rank[queries] <= 1).float().mean().item(),
                                f"{name} P@{PRECISION_K}": 100.0 * precision, f"{name} lift@{PRECISION_K}": lift})
        if precisions:
            metrics[f"class P@{PRECISION_K}"] = 100.0 * sum(precisions) / len(precisions)
        if lifts:
            metrics[f"class lift@{PRECISION_K}"] = sum(lifts) / len(lifts)
        return metrics

    def confusion(self):
        # Row c: for the queries whose image has main class c (the last is OTHER), the share (%) of their top PRECISION_K targets in each class.
        count = len(CLASS_NAMES) + 1
        top_classes = self.target_main_classes[self._ranked[3]]
        matrix = torch.zeros(count, count)
        for index in range(count):
            retrieved = top_classes[self.query_main_classes == index].flatten()
            if len(retrieved):
                matrix[index] = 100.0 * torch.bincount(retrieved, minlength=count).float().cpu() / len(retrieved)
        return matrix


@torch.no_grad()
def evaluate(model, data, image_count=None):
    # The metrics of every search in the model's setup.evaluate, keyed by search name, on the first image_count images (all by default).
    searches = model.setup.evaluate
    embeddings = embed(model, data, [modality for search in searches for modality in search], image_count)
    return {search_name(search): Search(data, embeddings, *search, image_count).metrics() for search in searches}


def describe(metrics):
    return (
        "R@1/5/10 " + "/".join(f"{metrics[f'R@{k}']:.1f}" for k in RECALL_KS)
        + f" | MRR {metrics['MRR']:.3f} | median rank {metrics['median rank']:.0f}"
        + f" | cos own {metrics['own cos']:.3f} other {metrics['other cos']:.3f}"
        + (f" | class P@{PRECISION_K} {metrics[f'class P@{PRECISION_K}']:.1f}" if f"class P@{PRECISION_K}" in metrics else "")
    )
