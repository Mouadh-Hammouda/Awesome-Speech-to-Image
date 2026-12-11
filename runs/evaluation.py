"""How well a search finds each query's own targets, by one rule and one chunked scoring, for training and the tools."""

from functools import cached_property

import torch

from runs.metrics import CLASS_NAMES, METRICS, PRECISION_K, Queries, key
from training.batches import Owner

# Queries are scored against all targets this many at a time, so 10,000 x 10,000 score matrices never sit in memory at once.
CHUNK_SIZE = 2048
# Added to the targets' covariance, relative to its mean variance: unit vectors leave it singular.
RIDGE = 1e-3
# The distances are averaged over at most this many evenly spaced queries (to every target): Manhattan has no matrix
# product to lean on, and 25,000 clips x 25,000 captions took minutes, while a mean over this many barely moves.
DISTANCE_QUERIES = 2000
# Manhattan distance takes a query x target x dimension array (cdist builds it whole on MPS), so it is made this many elements at a time.
MANHATTAN_ELEMENTS = 2**26


def manhattan(queries, targets):
    rows = max(1, MANHATTAN_ELEMENTS // targets.numel())
    return torch.cat([(queries[start:start + rows, None] - targets[None]).abs().sum(dim=2) for start in range(0, len(queries), rows)])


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
    # A query's own targets are as batches.Owner says. by_image judges a row -> row search by image instead: any caption of the clip's photo is its own.
    def __init__(self, data, embeddings, query, target, image_count=None, by_image=False):
        self.queries, self.targets = embeddings[query], embeddings[target]
        device = self.queries.device
        query_indices, target_indices = indices_of(data, query, image_count), indices_of(data, target, image_count)
        self.owner = Owner(data, query, query_indices, target, target_indices, by_image, device)
        query_images, target_images = self.owner.first_images, self.owner.second_images
        classes, main_classes = data.image_classes.to(device), data.image_main_classes.to(device)
        self.query_classes, self.target_classes = classes[query_images], classes[target_images]
        self.query_main_classes, self.target_main_classes = main_classes[query_images], main_classes[target_images]

    def scores(self, queries):
        # The cosine of the queries at these positions (a slice or index tensor) to every target.
        return self.queries[queries] @ self.targets.T

    def is_own(self, queries):
        return self.owner.own(queries)

    @cached_property
    def _whitening(self):
        # The matrix that takes embeddings to where the targets' covariance is the identity (Cholesky, worked out on the CPU in float64).
        targets = self.targets.cpu().double()
        covariance = torch.cov(targets.T).reshape(targets.shape[1], targets.shape[1])
        covariance += RIDGE * covariance.diagonal().mean().clamp(min=1e-12) * torch.eye(len(covariance), dtype=covariance.dtype)
        lower = torch.linalg.cholesky(covariance)
        return torch.linalg.solve_triangular(lower, torch.eye(len(lower), dtype=lower.dtype), upper=False).T.float().to(self.targets.device)

    @cached_property
    def _whitened_targets(self):
        return self.targets.float() @ self._whitening

    def distances(self, queries):
        # The Manhattan, Euclidean and Mahalanobis distances of the queries at these positions to every target.
        chosen, targets = self.queries[queries].float(), self.targets.float()
        return {"manhattan": manhattan(chosen, targets), "euclidean": torch.cdist(chosen, targets),
                "mahalanobis": torch.cdist(chosen @ self._whitening, self._whitened_targets)}

    @cached_property
    def _ranked(self):
        # Per query: the rank of its best own target (1 when nothing scores higher), the cosine to it,
        # the mean cosine to every other target, and its top PRECISION_K targets.
        chunks = []
        for start in range(0, len(self.queries), CHUNK_SIZE):
            queries = slice(start, start + CHUNK_SIZE)
            scores, is_own = self.scores(queries), self.is_own(queries)
            others = (~is_own).sum(dim=1).clamp(min=1)
            own = scores.masked_fill(~is_own, float("-inf")).max(dim=1).values
            chunk = {"rank": (scores > own[:, None]).sum(dim=1) + 1, "own cos": own, "other cos": scores.masked_fill(is_own, 0).sum(dim=1) / others,
                     "top": scores.topk(min(PRECISION_K, scores.shape[1]), dim=1).indices}
            chunks.append(chunk)
        return {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}

    @cached_property
    def _distance_sample(self):
        # The positions of the DISTANCE_QUERIES evenly spaced queries the distances are taken on.
        return torch.linspace(0, len(self.queries) - 1, min(DISTANCE_QUERIES, len(self.queries))).round().long().unique().to(self.queries.device)

    @cached_property
    def _distances(self):
        # Per sampled query and distance: the one to its nearest own target, and the mean to every other.
        chunks = []
        for queries in self._distance_sample.split(CHUNK_SIZE):
            is_own = self.is_own(queries)
            others = (~is_own).sum(dim=1).clamp(min=1)
            chunk = {}
            for name, distances in self.distances(queries).items():
                chunk[f"own {name}"] = distances.masked_fill(~is_own, float("inf")).min(dim=1).values
                chunk[f"other {name}"] = distances.masked_fill(is_own, 0).sum(dim=1) / others
            chunks.append(chunk)
        return {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}

    def ranks(self):
        return self._ranked["rank"]

    def group(self, class_index=None):
        # The Queries of every query, or of those whose image has the class at class_index.
        ranked, distances = self._ranked, self._distances
        mask = torch.ones(len(self.queries), dtype=torch.bool, device=self.queries.device) if class_index is None else self.query_classes[:, class_index]
        sampled = mask[self._distance_sample]
        measures = {"own cos": ranked["own cos"][mask], "other cos": ranked["other cos"][mask], **{name: values[sampled] for name, values in distances.items()}}
        return Queries(ranked["rank"][mask], ranked["top"][mask], self.query_classes[mask], self.target_classes, measures, class_index)

    def metrics(self):
        # Every metric of runs.metrics.METRICS, over all queries and over each class with queries, keyed by runs.metrics.key.
        metrics = {}
        for class_index, class_name in [(None, None), *enumerate(CLASS_NAMES)]:
            queries = self.group(class_index)
            if len(queries.rank):
                metrics.update({key(metric.name, class_name): metric.compute(queries) for metric in METRICS})
        return metrics

    def confusion(self):
        # Row c: for the queries whose image has main class c (the last is OTHER), the share (%) of their top PRECISION_K targets in each class.
        count = len(CLASS_NAMES) + 1
        top_classes = self.target_main_classes[self._ranked["top"]]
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

