"""Training curves of runs, from their training_metrics.csv, and the class confusion matrix plot. No pyplot, so it is safe inside training."""

import csv
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

STYLES = ("-", "--", ":", "-.")


def read_metrics(folder):
    with open(Path(folder) / "training_metrics.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    return {key: [float(row[key]) if row[key] else float("nan") for row in rows] for key in rows[0]} if rows else {}


def read_config(folder):
    config_file = Path(folder) / "run_config.json"
    return json.loads(config_file.read_text()) if config_file.exists() else {}


def searches(metrics):
    # The val searches a run logged, first (the one that picks the best model) first.
    return list(dict.fromkeys(key.split(" ")[1] for key in metrics if key.startswith("val ")))


def panels(metrics):
    # (title, [(column, label)]) of every panel, from the columns the run logged.
    names = searches(metrics)
    first = names[0]
    return [
        ("training loss (augmented)", [("loss", "train")]),
        (f"{first} R@1 (%)", [(f"val {first} R@1", "val"), (f"train {first} R@1", "train (subset)")]),
        ("R@1 (%), val", [(f"val {name} R@1", name) for name in names]),
        ("R@10 (%), val", [(f"val {name} R@10", name) for name in names]),
        ("MRR, val", [(f"val {name} MRR", name) for name in names]),
        ("median rank, val", [(f"val {name} median rank", name) for name in names]),
        (f"{first} cosine, val", [(f"val {first} own cos", "own target"), (f"val {first} other cos", "others")]),
        ("class P@10 (%), val, average over classes", [(f"val {name} class P@10", name) for name in names]),
        ("learned temperature", [(key, key.removeprefix("temperature ")) for key in metrics if key.startswith("temperature ")]),
        ("learning rate", [("lr", "learning rate")]),
    ]


def plot_runs(folders, output_file):
    # One run gets a colour per line; several get a colour per run, with line styles telling the curves apart.
    figure = Figure(figsize=(22, 9))
    axes = figure.subplots(2, 5).flatten()
    titles = None
    for run_index, folder in enumerate(folders):
        metrics = read_metrics(folder)
        if not metrics:
            continue
        run_panels = panels(metrics)
        titles = titles or [title for title, _ in run_panels]
        for axis, (_, lines) in zip(axes, run_panels):
            for line_index, (key, label) in enumerate(lines):
                if key not in metrics:
                    continue
                colour = f"C{run_index}" if len(folders) > 1 else f"C{line_index}"
                style = STYLES[line_index % len(STYLES)] if len(folders) > 1 else "-"
                seen = label in axis.get_legend_handles_labels()[1]
                axis.plot(metrics["epoch"], metrics[key], style, color=colour, linewidth=1.4, label=None if seen else label)
        # The best epoch, by the first search's val R@1.
        key = run_panels[1][1][0][0]
        best = max(range(len(metrics["epoch"])), key=lambda row: metrics[key][row])
        colour = f"C{run_index}" if len(folders) > 1 else "C0"
        axes[1].plot(metrics["epoch"][best], metrics[key][best], "o", color=colour)
        axes[1].annotate(f"{metrics[key][best]:.1f} (epoch {metrics['epoch'][best]:.0f})", (metrics["epoch"][best], metrics[key][best]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=colour)
    for axis, title in zip(axes, titles or []):
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        if len(axis.get_legend_handles_labels()[0]) > 1 or len(folders) > 1:
            axis.legend(fontsize=7, frameon=False)
    if len(folders) > 1:
        runs = [Line2D([], [], color=f"C{index}", linewidth=2, label=str(folder)) for index, folder in enumerate(folders)]
        figure.legend(handles=runs, loc="upper center", ncol=4, fontsize=9, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        figure.suptitle(f"{folders[0]} ({read_config(folders[0]).get('setup', 'unknown setup')})", fontsize=11, color="grey")
        figure.tight_layout()
    figure.savefig(output_file, dpi=110)


def plot_run(folder):
    plot_runs([Path(folder)], Path(folder) / "training_curves.png")


def plot_confusion(matrix, class_names, output_file, title):
    # matrix from training.evaluation.Search.confusion: rows are the class of the query's image, columns the classes of its top-10 results (%).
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
