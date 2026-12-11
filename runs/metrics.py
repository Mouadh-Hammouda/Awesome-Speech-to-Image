"""Every search metric, one class each. A subclass of Metric defined here is computed overall and for each class, logged
to training_metrics.csv and evaluation.csv, printed in the tables, plotted, and can be a setup's select."""

import math
from dataclasses import dataclass

import torch

from dataset.classes import CLASSES

CLASS_NAMES = list(CLASSES)
PRECISION_K = 10
# People are in too many images to be informative: their own class precision is reported, but not averaged in.
NOT_AVERAGED = {"PEOPLE"}


@dataclass
class Queries:
    # The queries a metric is computed over: all of a search's, or (class_index) only those whose image has that class.
    # class_indices are the classes the search is judged on: those its Split was restricted to, else every class.
    # Per query, in the same order: rank of its best own target (1 when nothing scores higher), its top PRECISION_K
    # targets, and its classes (query x class, bool). measures holds, per Distance, "own <name>" (to its closest own
    # target) and "other <name>" (mean to the other targets), for every query or, for a sampled distance, the sampled ones.
    rank: torch.Tensor
    top: torch.Tensor
    classes: torch.Tensor
    target_classes: torch.Tensor
    measures: dict
    class_index: int | None
    class_indices: list


# Every metric, in the order they are defined here: a Metric subclass with a name adds itself, a Distance adds two.
METRICS = []
# Every Distance subclass, which Search measures each query's own and other targets by.
DISTANCES = []


class Metric:
    name: str
    # How tables and the console print it.
    format = ".1f"
    # Decides which model a setup's select keeps.
    higher_is_better = True
    # On the line printed every epoch and in compare_runs.
    summary = False
    # The plot panel; metrics that share one are drawn together. None leaves it out of the plots.
    panel = None
    # Computed after every training epoch, so it is plotted and can be a setup's select. A slow one is False: then it is
    # only computed for evaluation.csv, from the best model at the end and by scripts.evaluate.
    per_epoch = True

    def __init_subclass__(cls):
        super().__init_subclass__()
        if "name" in cls.__dict__:
            METRICS.append(cls())

    def compute(self, queries):
        raise NotImplementedError


class RecallAt1(Metric):
    name, summary, panel = "R@1", True, "R@1 (%)"

    def compute(self, queries):
        return 100.0 * (queries.rank <= 1).float().mean().item()


class RecallAt5(Metric):
    name, summary, panel = "R@5", True, "R@5 (%)"

    def compute(self, queries):
        return 100.0 * (queries.rank <= 5).float().mean().item()


class RecallAt10(Metric):
    name, summary, panel = "R@10", True, "R@10 (%)"

    def compute(self, queries):
        return 100.0 * (queries.rank <= 10).float().mean().item()


class MeanReciprocalRank(Metric):
    name, format, summary, panel = "MRR", ".3f", True, "MRR"

    def compute(self, queries):
        return (1.0 / queries.rank).mean().item()


class MedianRank(Metric):
    name, format, higher_is_better, summary, panel = "median rank", ".0f", False, True, "median rank"

    def compute(self, queries):
        return queries.rank.float().median().item()


class Distance:
    # How far a query is from a target. Each one is logged as two metrics: "own <name>", to the query's closest own
    # target, and "other <name>", the mean to every other target. Closer to the own and further from the others is better.
    name: str
    # A similarity such as the cosine is closer when higher; a distance when lower.
    higher_is_closer = False
    # Worked out on an evenly spaced sample of queries only (evaluation.DISTANCE_QUERIES), for a slow one.
    sampled = True
    summary = False
    # As Metric.per_epoch.
    per_epoch = True

    def __init_subclass__(cls):
        super().__init_subclass__()
        distance = cls()
        DISTANCES.append(distance)
        METRICS.extend([DistanceMetric(distance, "own"), DistanceMetric(distance, "other")])

    def prepare(self, targets):
        # Whatever between needs of all the targets, worked out once per search.
        return targets

    def between(self, queries, prepared):
        # queries x targets.
        raise NotImplementedError


class DistanceMetric(Metric):
    format = ".3f"

    def __init__(self, distance, side):
        self.name, self.panel, self.summary = f"{side} {distance.name}", distance.name, distance.summary
        self.higher_is_better = (side == "own") == distance.higher_is_closer
        self.per_epoch = distance.per_epoch

    def compute(self, queries):
        return queries.measures[self.name].mean().item()


class Cosine(Distance):
    name, higher_is_closer, sampled, summary = "cos", True, False, True

    def between(self, queries, targets):
        return queries @ targets.T


class Manhattan(Distance):
    # L1. It takes a query x target x dimension array (cdist builds it whole on MPS), so it is made this many elements at a time.
    name = "manhattan"
    elements = 2**26
    # About 45 s an epoch for image_to_caption on an M1, its two searches on val and the train subset; the others take about 1 s.
    per_epoch = False

    def between(self, queries, targets):
        rows = max(1, self.elements // targets.numel())
        return torch.cat([(queries[start:start + rows, None] - targets[None]).abs().sum(dim=2) for start in range(0, len(queries), rows)])


class Euclidean(Distance):
    # L2.
    name = "euclidean"

    def between(self, queries, targets):
        return torch.cdist(queries, targets)


class Mahalanobis(Distance):
    # Euclidean once the targets' covariance is the identity.
    name = "mahalanobis"
    # Added to the targets' covariance, relative to its mean variance: unit vectors leave it singular.
    ridge = 1e-3

    def prepare(self, targets):
        # The whitening matrix (Cholesky, worked out on the CPU in float64) and the whitened targets.
        double = targets.cpu().double()
        covariance = torch.cov(double.T).reshape(double.shape[1], double.shape[1])
        covariance += self.ridge * covariance.diagonal().mean().clamp(min=1e-12) * torch.eye(len(covariance), dtype=covariance.dtype)
        lower = torch.linalg.cholesky(covariance)
        whitening = torch.linalg.solve_triangular(lower, torch.eye(len(lower), dtype=lower.dtype), upper=False).T.float().to(targets.device)
        return whitening, targets @ whitening

    def between(self, queries, prepared):
        whitening, targets = prepared
        return torch.cdist(queries @ whitening, targets)


def class_precisions(queries):
    # {class index: share of the top PRECISION_K targets of its queries that have the class too}: the one class of a
    # class's queries, else every averaged class of the search that has queries.
    if queries.class_index is not None:
        indices = [queries.class_index]
    else:
        indices = [index for index in queries.class_indices if CLASS_NAMES[index] not in NOT_AVERAGED]
    top_share = queries.target_classes[queries.top].float().mean(dim=1)
    return {index: top_share[queries.classes[:, index], index].mean().item() for index in indices if queries.classes[:, index].any()}


class ClassPrecision(Metric):
    name, summary, panel = f"class P@{PRECISION_K}", True, f"class P@{PRECISION_K} (%)"

    def compute(self, queries):
        values = list(class_precisions(queries).values())
        return 100.0 * sum(values) / len(values) if values else math.nan


class ClassLift(Metric):
    # Class precision over the share of targets with the class, i.e. over chance.
    name, format, panel = f"class lift@{PRECISION_K}", ".2f", f"class lift@{PRECISION_K}"

    def compute(self, queries):
        chance = queries.target_classes.float().mean(dim=0)
        values = [precision / chance[index].item() for index, precision in class_precisions(queries).items() if chance[index] > 0]
        return sum(values) / len(values) if values else math.nan


class QueryCount(Metric):
    name, format = "queries", ".0f"

    def compute(self, queries):
        return len(queries.rank)


BY_NAME = {metric.name: metric for metric in METRICS}


def key(metric, class_name=None):
    # A metric's key in a search's results: "R@1" overall, "CAT R@1" over the queries whose image is a cat.
    return metric if class_name is None else f"{class_name} {metric}"


def split_key(name):
    # (class name or None, metric name) of a key made by key.
    first, _, rest = name.partition(" ")
    return (first, rest) if first in CLASSES and rest else (None, name)


def find(name):
    # The Metric of a key, e.g. "CAT R@1"; None for anything else, such as a pair's loss.
    return BY_NAME.get(split_key(name)[1])


def better(name, value):
    # The value turned so that higher is always better, for picking the best model.
    return value if find(name).higher_is_better else -value


def formatted(name, value):
    if value is None:
        return "-"
    metric = find(name)
    return f"{value:{metric.format if metric else '.3f'}}"


def panels():
    # {panel title: [metric names]} of every plotted metric, in METRICS order.
    titles = {}
    for metric in METRICS:
        if metric.panel and metric.per_epoch:
            titles.setdefault(metric.panel, []).append(metric.name)
    return titles


def describe(metrics):
    # The summary metrics of one search, overall, on one line.
    return " | ".join(f"{metric.name} {formatted(metric.name, metrics[metric.name])}" for metric in METRICS if metric.summary and metric.name in metrics)


def print_table(results, labels=("split", "search")):
    # One row per outer key, inner key and class (overall first), one column per metric; results is {a: {b: {key: value}}}.
    rows = []
    for outer, inner_results in results.items():
        for inner, values in inner_results.items():
            groups = {}
            for name, value in values.items():
                class_name, metric = split_key(name)
                groups.setdefault(class_name or "all", {})[metric] = value
            rows += [(outer, inner, group, metrics) for group, metrics in groups.items()]
    names = list(dict.fromkeys(name for *_, metrics in rows for name in metrics))
    header = [*labels, "class", *names]
    table = [header] + [[outer, inner, group, *(formatted(name, metrics.get(name)) for name in names)] for outer, inner, group, metrics in rows]
    widths = [max(len(row[column]) for row in table) for column in range(len(header))]
    for index, row in enumerate(table):
        print("  ".join(value.ljust(width) if column < 3 else value.rjust(width) for column, (value, width) in enumerate(zip(row, widths))))
        if index == 0:
            print("  ".join("-" * width for width in widths))
