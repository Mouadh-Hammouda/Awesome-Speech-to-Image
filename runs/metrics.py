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
    # Per query, in the same order: rank of its best own target (1 when nothing scores higher), its top PRECISION_K
    # targets, and its classes (query x class, bool). measures holds per-query means: "own cos" and "other cos" for every
    # query, "own manhattan", "other manhattan" and the same for euclidean and mahalanobis for those among the evenly spaced sample the distances are taken on.
    rank: torch.Tensor
    top: torch.Tensor
    classes: torch.Tensor
    target_classes: torch.Tensor
    measures: dict
    class_index: int | None


# Every Metric subclass, in the order they are defined here; a subclass adds itself.
METRICS = []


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

    def __init_subclass__(cls):
        super().__init_subclass__()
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


# Closer to the own target is better, and further from the others: a cosine is closer when higher, a distance when lower.
class OwnCosine(Metric):
    name, format, summary, panel = "own cos", ".3f", True, "cos"

    def compute(self, queries):
        return queries.measures["own cos"].mean().item()


class OtherCosine(Metric):
    name, format, higher_is_better, summary, panel = "other cos", ".3f", False, True, "cos"

    def compute(self, queries):
        return queries.measures["other cos"].mean().item()


# Manhattan (L1) distance.
class OwnManhattan(Metric):
    name, format, higher_is_better, panel = "own manhattan", ".3f", False, "manhattan"

    def compute(self, queries):
        return queries.measures["own manhattan"].mean().item()


class OtherManhattan(Metric):
    name, format, panel = "other manhattan", ".3f", "manhattan"

    def compute(self, queries):
        return queries.measures["other manhattan"].mean().item()


# Euclidean (L2) distance.
class OwnEuclidean(Metric):
    name, format, higher_is_better, panel = "own euclidean", ".3f", False, "euclidean"

    def compute(self, queries):
        return queries.measures["own euclidean"].mean().item()


class OtherEuclidean(Metric):
    name, format, panel = "other euclidean", ".3f", "euclidean"

    def compute(self, queries):
        return queries.measures["other euclidean"].mean().item()


# Mahalanobis distance: Euclidean once the targets' covariance is the identity.
class OwnMahalanobis(Metric):
    name, format, higher_is_better, panel = "own mahalanobis", ".3f", False, "mahalanobis"

    def compute(self, queries):
        return queries.measures["own mahalanobis"].mean().item()


class OtherMahalanobis(Metric):
    name, format, panel = "other mahalanobis", ".3f", "mahalanobis"

    def compute(self, queries):
        return queries.measures["other mahalanobis"].mean().item()


def class_precisions(queries):
    # {class index: share of the top PRECISION_K targets of its queries that have the class too}: the one class of a
    # class's queries, else every averaged class that has queries.
    if queries.class_index is not None:
        indices = [queries.class_index]
    else:
        indices = [index for index, name in enumerate(CLASS_NAMES) if name not in NOT_AVERAGED]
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
        if metric.panel:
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
