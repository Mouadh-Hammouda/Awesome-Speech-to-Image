"""How well a search finds each query's own targets, by one rule and one chunked scoring, for training and the tools."""

from functools import cached_property

import torch

from runs.metrics import CLASS_NAMES, DISTANCES, METRICS, PRECISION_K, Queries, key
from training.batches import Owner

# Queries are scored against all targets this many at a time, so 10,000 x 10,000 score matrices never sit in memory at once.
CHUNK_SIZE = 2048
# A sampled Distance is averaged over at most this many evenly spaced queries (to every target): Manhattan has no matrix
# product to lean on, and 25,000 clips x 25,000 captions took minutes, while a mean over this many barely moves.
DISTANCE_QUERIES = 2000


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
    # per_epoch keeps to the metrics and distances computed every training epoch.
    def __init__(self, data, embeddings, query, target, image_count=None, by_image=False, per_epoch=False):
        self.distances = [distance for distance in DISTANCES if distance.per_epoch or not per_epoch]
        self.measured_metrics = [metric for metric in METRICS if metric.per_epoch or not per_epoch]
        self.queries, self.targets = embeddings[query], embeddings[target]
        # The classes it is judged on: those the Split was restricted to, else every class.
        self.class_indices = [index for index, name in enumerate(CLASS_NAMES) if data.class_names is None or name in data.class_names]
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
    def _ranked(self):
        # Per query: the rank of its best own target by cosine (1 when nothing scores higher), and its top PRECISION_K targets.
        chunks = []
        for start in range(0, len(self.queries), CHUNK_SIZE):
            queries = slice(start, start + CHUNK_SIZE)
            scores, is_own = self.scores(queries), self.is_own(queries)
            own = scores.masked_fill(~is_own, float("-inf")).max(dim=1).values
            chunks.append({"rank": (scores > own[:, None]).sum(dim=1) + 1, "top": scores.topk(min(PRECISION_K, scores.shape[1]), dim=1).indices})
        return {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}

    @cached_property
    def _sample(self):
        # The positions of the DISTANCE_QUERIES evenly spaced queries a sampled Distance is taken on.
        return torch.linspace(0, len(self.queries) - 1, min(DISTANCE_QUERIES, len(self.queries))).round().long().unique().to(self.queries.device)

    @cached_property
    def _measured(self):
        # Per Distance: the positions of the queries it was taken on, and per query its value to the closest own target
        # ("own <name>") and its mean to every other target ("other <name>").
        measured = {}
        everyone = torch.arange(len(self.queries), device=self.queries.device)
        for distance in self.distances:
            positions = self._sample if distance.sampled else everyone
            prepared = distance.prepare(self.targets.float())
            own, other = [], []
            for queries in positions.split(CHUNK_SIZE):
                values, is_own = distance.between(self.queries[queries].float(), prepared), self.is_own(queries)
                if distance.higher_is_closer:
                    own.append(values.masked_fill(~is_own, float("-inf")).max(dim=1).values)
                else:
                    own.append(values.masked_fill(~is_own, float("inf")).min(dim=1).values)
                other.append(values.masked_fill(is_own, 0).sum(dim=1) / (~is_own).sum(dim=1).clamp(min=1))
            measured[distance.name] = positions, {f"own {distance.name}": torch.cat(own), f"other {distance.name}": torch.cat(other)}
        return measured

    def ranks(self):
        return self._ranked["rank"]

    def group(self, class_index=None):
        # The Queries of every query, or of those whose image has the class at class_index.
        ranked = self._ranked
        mask = torch.ones(len(self.queries), dtype=torch.bool, device=self.queries.device) if class_index is None else self.query_classes[:, class_index]
        measures = {name: values[mask[positions]] for positions, measured in self._measured.values() for name, values in measured.items()}
        return Queries(ranked["rank"][mask], ranked["top"][mask], self.query_classes[mask], self.target_classes, measures, class_index, self.class_indices)

    def metrics(self):
        # Every metric of runs.metrics.METRICS, over all queries and over each class of the search that has queries, keyed by runs.metrics.key.
        metrics = {}
        for class_index, class_name in [(None, None), *((index, CLASS_NAMES[index]) for index in self.class_indices)]:
            queries = self.group(class_index)
            if len(queries.rank):
                metrics.update({key(metric.name, class_name): metric.compute(queries) for metric in self.measured_metrics})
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
def evaluate(model, data, image_count=None, per_epoch=False):
    # The metrics of every search in the model's setup.evaluate, keyed by search name, on the first image_count images (all by
    # default); per_epoch keeps to those computed after every training epoch.
    searches = model.setup.evaluate
    embeddings = embed(model, data, [modality for search in searches for modality in search], image_count)
    return {search_name(search): Search(data, embeddings, *search, image_count, per_epoch=per_epoch).metrics() for search in searches}

