"""How metrics are keyed per class, compared, formatted, written and grouped into plot panels; the metrics themselves are in metrics.py."""

import csv

from core.dataset.classes import CLASSES
from metrics import METRICS, Metric

CLASS_NAMES = list(CLASSES)


def key(metric, class_name=None):
    # A metric's key in a search's results: "R@1" overall, "CAT R@1" over the queries whose image is a cat.
    return metric if class_name is None else f"{class_name} {metric}"


def split_key(name):
    # (class name or None, metric name) of a key made by key.
    first, _, rest = name.partition(" ")
    return (first, rest) if first in CLASSES and rest else (None, name)


def metric(name):
    # The Metric of a key made by key; any other column, such as "loss", as a plain Metric.
    return METRICS.get(split_key(name)[1], Metric(name))


def better(name, value):
    # The value turned so that higher is always better, for picking the best model.
    return -value if metric(name).lower_is_better else value


def formatted(name, value):
    return "-" if value is None else f"{value:{metric(name).format}}"


# {plot panel title: metrics drawn in it}.
PANELS = {}
for each in METRICS.values():
    if each.plot and each.per_epoch:
        PANELS.setdefault(each.panel or each.name, []).append(each.name)


def write_table(results, file, labels=("split", "search")):
    # A CSV with one row per outer and inner key, one column per metric; results is {a: {b: {metric: value}}}.
    rows = [{labels[0]: outer, labels[1]: inner, **metrics} for outer, inner_results in results.items() for inner, metrics in inner_results.items()]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(file, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: value if isinstance(value, (int, str)) else float(f"{value:.6g}") for key, value in row.items()} for row in rows)
    return file
