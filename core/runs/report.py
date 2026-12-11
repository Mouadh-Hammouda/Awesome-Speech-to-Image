"""How metrics are keyed per class, compared, formatted, printed and grouped into plot panels; the metrics themselves are in metrics.py."""

from core.dataset.classes import CLASSES
from metrics import DISTANCES, FORMATS, LOWER_IS_BETTER, NAMES, SUMMARY

CLASS_NAMES = list(CLASSES)


def key(metric, class_name=None):
    # A metric's key in a search's results: "R@1" overall, "CAT R@1" over the queries whose image is a cat.
    return metric if class_name is None else f"{class_name} {metric}"


def split_key(name):
    # (class name or None, metric name) of a key made by key.
    first, _, rest = name.partition(" ")
    return (first, rest) if first in CLASSES and rest else (None, name)


def distance_of(name):
    # The Distance of an "own <name>" or "other <name>" metric, else None.
    side, _, rest = name.partition(" ")
    return next((distance for distance in DISTANCES if distance.name == rest), None) if side in ("own", "other") else None


def per_epoch(name):
    distance = distance_of(split_key(name)[1])
    return distance is None or distance.per_epoch


def higher_is_better(name):
    metric = split_key(name)[1]
    distance = distance_of(metric)
    if distance:
        return metric.startswith("own") == distance.higher_is_closer
    return metric not in LOWER_IS_BETTER


def better(name, value):
    # The value turned so that higher is always better, for picking the best model.
    return value if higher_is_better(name) else -value




def formatted(name, value):
    return "-" if value is None else f"{value:{FORMATS.get(split_key(name)[1], '.3f')}}"


# {plot panel title: metrics drawn in it}: one panel per metric computed every epoch, a distance's own and other sharing one.
PANELS = {}
for name in NAMES:
    if name != "queries" and per_epoch(name):
        distance = distance_of(name)
        PANELS.setdefault(distance.name if distance else name, []).append(name)


def describe(metrics):
    # The summary metrics of one search, overall, on one line.
    return " | ".join(f"{name} {formatted(name, metrics[name])}" for name in SUMMARY if name in metrics)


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
