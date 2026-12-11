"""How well a search finds each query's own targets, by one rule and one chunked scoring, for training and the tools."""

from functools import cached_property

import torch

from dataset.classes import CLASSES
from training.batches import Owner

RECALL_KS = (1, 5, 10)
PRECISION_K = 10
# People are in too many images to be informative.
NOT_AVERAGED = {"PEOPLE"}
# Queries are scored against all targets this many at a time, so 10,000 x 10,000 score matrices never sit in memory at once.
CHUNK_SIZE = 2048
# Distances from a query to its best own target and to the others, next to the cosine: Manhattan (L1), Euclidean (L2),
# and Mahalanobis, which is Euclidean once the targets' covariance is the identity.
DISTANCES = ("manhattan", "euclidean", "mahalanobis")
# Added to the targets' covariance, relative to its mean variance: unit vectors leave it singular.
RIDGE = 1e-3
# The distances are averaged over at most this many evenly spaced queries (to every target): Manhattan has no matrix
# product to lean on, and 25,000 clips x 25,000 captions took minutes, while a mean over this many barely moves.
DISTANCE_QUERIES = 2000
# Manhattan distance takes a query x target x dimension array (cdist builds it whole on MPS), so it is made this many elements at a time.
MANHATTAN_ELEMENTS = 2**26
CLASS_NAMES = list(CLASSES)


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
    def _distances(self):
        # Per sampled query (DISTANCE_QUERIES) and distance: the one to its nearest own target, and the mean to every other.
        sample = torch.linspace(0, len(self.queries) - 1, min(DISTANCE_QUERIES, len(self.queries))).round().long().unique().to(self.queries.device)
        chunks = []
        for queries in sample.split(CHUNK_SIZE):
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

    def metrics(self, per_class=False):
        # Recall and precision in percent. Class P@K is, per class, the share of its queries' top PRECISION_K targets
        # that have the class too, averaged over the classes. per_class adds each class's queries, R@1, P@K and lift
        # (P@K over the share of targets with the class, i.e. over chance), and the average lift.
        ranked = self._ranked
        rank, top = ranked["rank"], ranked["top"]
        metrics = {f"R@{k}": 100.0 * (rank <= k).float().mean().item() for k in RECALL_KS}
        metrics.update({"MRR": (1.0 / rank).mean().item(), "median rank": rank.float().median().item()})
        measured = {**ranked, **self._distances}
        metrics.update({f"{side} {name}": measured[f"{side} {name}"].mean().item() for name in ("cos", *DISTANCES) for side in ("own", "other")})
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


def describe(metrics):
    return (
        "R@1/5/10 " + "/".join(f"{metrics[f'R@{k}']:.1f}" for k in RECALL_KS)
        + f" | MRR {metrics['MRR']:.3f} | median rank {metrics['median rank']:.0f}"
        + "".join(f" | {name} own {metrics[f'own {name}']:.3f} other {metrics[f'other {name}']:.3f}" for name in ("cos", *DISTANCES) if f"own {name}" in metrics)
        + (f" | class P@{PRECISION_K} {metrics[f'class P@{PRECISION_K}']:.1f}" if f"class P@{PRECISION_K}" in metrics else "")
    )
