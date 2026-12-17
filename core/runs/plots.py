"""Training curves of runs, from the history their Results read back, and the class confusion matrix plot. No pyplot, so it is safe inside training."""

import math

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from core.runs.report import CLASS_NAMES, PANELS, formatted, key, metric
from core.runs.run import column

STYLES = ("-", "--", ":", "-.")
COLUMNS = 5
# One meaning per visual cue across a single run's figure: line style is the split (val solid, train dashed), colour is the
# search (C0, C1, ... in the order of names), own and other have colours of their own, and anything else is black.
VAL, TRAIN = "-", "--"
NEUTRAL = "black"
SIDES = {"own": "C2", "other": "C7"}


def panels(history, names, select):
    # (title, [(values, label, colour, style)]) of every panel, from a run's history and its val search names; values is None
    # for anything it did not log. A metric panel shows each val search, or, when it holds several metrics (own and other),
    # each of the first search's.
    first = names[0]
    searches = {name: f"C{index}" for index, name in enumerate(names)}
    metrics = []
    for title, members in PANELS.items():
        if len(members) == 1:
            metrics.append((f"{title}, val", [(history.get(column("val", name, members[0])), name, searches[name], VAL) for name in names]))
        else:
            lines = [(history.get(column("val", first, member)), member, SIDES.get(member.split()[0], NEUTRAL), VAL) for member in members]
            metrics.append((f"{first} {title}, val", lines))
    temperatures = {name.removeprefix("temperature "): values for name, values in history.items() if name.startswith("temperature ")}
    return [
        # val first in every panel, so several runs also draw val solid and train dashed.
        ("loss", [(history.get("val loss"), "val", NEUTRAL, VAL), (history.get("loss"), "train (augmented)", NEUTRAL, TRAIN)]),
        (f"{first} {select}", [(history.get(column("val", first, select)), "val", searches[first], VAL),
                               (history.get(column("train", first, select)), "train (subset)", searches[first], TRAIN)]),
        *metrics,
        ("learned temperature", [(values, pair, NEUTRAL, VAL) for pair, values in temperatures.items()]),
        ("learning rate", [(history.get("lr"), "learning rate", NEUTRAL, VAL)]),
    ]


def grid(count):
    rows = math.ceil(count / COLUMNS)
    figure = Figure(figsize=(22, 4.4 * rows))
    return figure, figure.subplots(rows, COLUMNS, squeeze=False).flatten()


def finish(axes, titles, legend):
    for axis in axes[len(titles):]:
        axis.set_visible(False)
    for axis, title in zip(axes, titles):
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        if legend(axis):
            axis.legend(fontsize=7, frameon=False)


def plot_runs(runs, output_file):
    # runs are core.runs.run.Results. One run draws each line in the colour and style panels gives it; several get a colour per run,
    # with line styles telling the curves apart.
    histories = [(run, run.history()) for run in runs]
    histories = [(run, history) for run, history in histories if history is not None]
    if not histories:
        return
    select = histories[0][0].config().get("select", "R@1")
    titles = [title for title, _ in panels(histories[0][1], histories[0][0].searches(), select)]
    figure, axes = grid(len(titles))
    for run_index, (run, history) in enumerate(histories):
        run_panels = panels(history, run.searches(), select)
        epochs = history["epoch"]
        for axis, (_, lines) in zip(axes, run_panels):
            for line_index, (values, label, colour, style) in enumerate(lines):
                if values is None:
                    continue
                if len(runs) > 1:
                    colour, style = f"C{run_index}", STYLES[line_index % len(STYLES)]
                seen = label in axis.get_legend_handles_labels()[1]
                axis.plot(epochs, values, style, color=colour, linewidth=1.4, label=None if seen else label)
        # The best epoch, by the first search's val select metric.
        values = run_panels[1][1][0][0]
        if values:
            pick = min if metric(select).lower_is_better else max
            best = pick(range(len(epochs)), key=lambda row: values[row])
            colour = f"C{run_index}" if len(runs) > 1 else run_panels[1][1][0][2]
            axes[1].plot(epochs[best], values[best], "o", color=colour)
            axes[1].annotate(f"{formatted(select, values[best])} (epoch {epochs[best]:.0f})", (epochs[best], values[best]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=colour)
    finish(axes, titles, lambda axis: len(axis.get_legend_handles_labels()[0]) > 1 or (axis.get_legend_handles_labels()[0] and len(runs) > 1))
    if len(runs) > 1:
        handles = [Line2D([], [], color=f"C{index}", linewidth=2, label=str(run.folder)) for index, run in enumerate(runs)]
        figure.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        figure.suptitle(f"{runs[0].folder} ({runs[0].setup_name() or 'unknown setup'})", fontsize=11, color="grey")
        figure.tight_layout()
    figure.savefig(output_file, dpi=110)


def plot_classes(run, output_file):
    # Every plotted metric of the first val search, one colour per class; metrics that share a panel differ by line style.
    history = run.history()
    if history is None:
        return
    first = run.searches()[0]
    titles = list(PANELS)
    figure, axes = grid(len(titles))
    for axis, members in zip(axes, PANELS.values()):
        for class_index, class_name in enumerate(CLASS_NAMES):
            for member_index, member in enumerate(members):
                values = history.get(column("val", first, key(member, class_name)))
                if values is not None:
                    axis.plot(history["epoch"], values, STYLES[member_index % len(STYLES)], color=f"C{class_index}", linewidth=1.2)
    # Only the classes the run logged, e.g. those it was trained on.
    logged = {class_name for class_name in CLASS_NAMES if any(name.startswith(f"val {first} {class_name} ") for name in history)}
    handles = [Line2D([], [], color=f"C{index}", linewidth=2, label=name) for index, name in enumerate(CLASS_NAMES) if name in logged]
    # A panel of several metrics, e.g. "own cos" and "other cos" under "cos", tells them apart by line style: "own" solid, "other" dashed.
    styles = dict.fromkeys(member.replace(title, "").strip() for title, members in PANELS.items() if len(members) > 1 for member in members)
    handles += [Line2D([], [], color="black", linestyle=STYLES[index], label=name) for index, name in enumerate(styles)]
    finish(axes, [f"{first} {title}, val" for title in titles], lambda axis: False)
    figure.suptitle(f"{run.folder}: per class", fontsize=11, color="grey")
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=len(handles), fontsize=9, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output_file, dpi=110)


def plot_run(run):
    # The curves of one run, as training_curves.png and, per class, training_curves_classes.png in its folder; returns the first.
    output_file = run.folder / "training_curves.png"
    plot_runs([run], output_file)
    plot_classes(run, run.folder / "training_curves_classes.png")
    return output_file


def plot_confusion(matrix, class_names, output_file, title):
    # matrix from core.runs.evaluation.Search.confusion: rows are the class of the query's image, columns the classes of its top-10 results (%).
    figure = Figure(figsize=(8.5, 7.5))
    axis = figure.subplots()
    image = axis.imshow(matrix.numpy(), cmap="Blues", vmin=0, vmax=100)
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            value = matrix[row, column].item()
            axis.text(column, row, f"{value:.0f}", ha="center", va="center", fontsize=9, color="white" if value > 50 else "black")
    axis.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    axis.set_yticks(range(len(class_names)), class_names)
    axis.set_xlabel("class of the retrieved top-10 results")
    axis.set_ylabel("class of the query's image")
    axis.set_title(title, fontsize=10)
    figure.colorbar(image, ax=axis, label="% of the top-10 results", shrink=0.8)
    figure.tight_layout()
    figure.savefig(output_file, dpi=120)
