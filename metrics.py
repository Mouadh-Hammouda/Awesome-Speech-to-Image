"""The search metrics, and the distances between a query and its targets, computed for every search overall and per class.

To add a metric: compute it in search_metrics and add a Metric for it to METRICS. It is then logged, printed, plotted and
can be a setup's select. A new distance is one function and one DISTANCES entry."""

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch

PRECISION_K = 10
# People are in too many images to be informative: their own class precision is reported, but not averaged in.
NOT_AVERAGED = {"PEOPLE"}


def cosine(targets):
    return lambda queries: queries @ targets.T


def euclidean(targets):
    return lambda queries: torch.cdist(queries, targets)


def manhattan(targets):
    # L1. cdist builds a whole query x target x dimension array on MPS, so it is made about 2**26 elements at a time.
    rows = max(1, 2**26 // targets.numel())
    return lambda queries: torch.cat([(queries[start:start + rows, None] - targets[None]).abs().sum(dim=2) for start in range(0, len(queries), rows)])


def mahalanobis(targets, ridge=1e-3):
    # Euclidean once the targets' covariance is the identity. The ridge, relative to the mean variance, keeps the
    # covariance of unit vectors invertible; the Cholesky is worked out on the CPU in float64.
    double = targets.cpu().double()
    covariance = torch.cov(double.T).reshape(double.shape[1], double.shape[1])
    covariance += ridge * covariance.diagonal().mean().clamp(min=1e-12) * torch.eye(len(covariance), dtype=covariance.dtype)
    lower = torch.linalg.cholesky(covariance)
    whitening = torch.linalg.solve_triangular(lower, torch.eye(len(lower), dtype=lower.dtype), upper=False).T.float().to(targets.device)
    whitened = targets @ whitening
    return lambda queries: torch.cdist(queries @ whitening, whitened)


class Distance(NamedTuple):
    # How far a query is from a target, logged as "own <name>" (to its closest own target) and "other <name>" (the mean to
    # every other target). measure(targets) gives a function from queries to their queries x targets values.
    name: str
    measure: Callable
    higher_is_closer: bool = False
    # Taken on an evenly spaced sample of queries only (evaluation.DISTANCE_QUERIES).
    sampled: bool = True
    # Computed after every training epoch; a slow one only for the final evaluation.
    per_epoch: bool = True


DISTANCES = [
    Distance("cos", cosine, higher_is_closer=True, sampled=False),
    # About 45 s an epoch for image_to_caption on an M1; the others take about 1 s.
    Distance("manhattan", manhattan, per_epoch=False),
    Distance("euclidean", euclidean),
    Distance("mahalanobis", mahalanobis),
]


def search_metrics(rank, top, classes, target_classes, class_indices, distances):
    # The metrics of some queries: rank of each one's best own target (1 when nothing scores higher), its top PRECISION_K
    # targets, its classes (query x class, bool), the classes its class precision is averaged over, and per distance metric
    # ("own cos", ...) its values.
    metrics = {
        "R@1": 100.0 * (rank <= 1).float().mean().item(),
        "R@5": 100.0 * (rank <= 5).float().mean().item(),
        "R@10": 100.0 * (rank <= 10).float().mean().item(),
        "MRR": (1.0 / rank).mean().item(),
        "median rank": rank.float().median().item(),
        **{name: values.mean().item() for name, values in distances.items()},
    }
    # Per class: the share of its queries' top PRECISION_K targets that have the class too, and that over chance.
    top_share = target_classes[top].float().mean(dim=1)
    chance = target_classes.float().mean(dim=0)
    precisions = {index: top_share[classes[:, index], index].mean().item() for index in class_indices if classes[:, index].any()}
    lifts = [precision / chance[index].item() for index, precision in precisions.items() if chance[index] > 0]
    metrics[f"class P@{PRECISION_K}"] = 100.0 * sum(precisions.values()) / len(precisions) if precisions else math.nan
    metrics[f"class lift@{PRECISION_K}"] = sum(lifts) / len(lifts) if lifts else math.nan
    metrics["queries"] = len(rank)
    return metrics


@dataclass(frozen=True)
class Metric:
    name: str
    format: str = ".3f"
    lower_is_better: bool = False
    # Computed after every training epoch, so it is plotted and can pick the best model; a slow one only for the final evaluation.
    per_epoch: bool = True
    # Printed every epoch and in compare_runs.
    summary: bool = False
    # Drawn in the training curves, in a panel of its own, or in this one, which a distance's own and other share.
    plot: bool = True
    panel: str | None = None


# Every metric search_metrics computes, by name.
METRICS = {metric.name: metric for metric in [
    Metric("R@1", ".1f", summary=True),
    Metric("R@5", ".1f", summary=True),
    Metric("R@10", ".1f", summary=True),
    Metric("MRR", summary=True),
    Metric("median rank", ".0f", lower_is_better=True, summary=True),
    *(Metric(f"{side} {distance.name}", lower_is_better=(side == "own") != distance.higher_is_closer, per_epoch=distance.per_epoch,
             summary=distance.name == "cos", panel=distance.name) for distance in DISTANCES for side in ("own", "other")),
    Metric(f"class P@{PRECISION_K}", ".1f", summary=True),
    Metric(f"class lift@{PRECISION_K}", ".2f"),
    Metric("queries", ".0f", plot=False),
]}
