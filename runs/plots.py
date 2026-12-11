"""Training curves of runs, from the history their Results read back, and the class confusion matrix plot. No pyplot, so it is safe inside training."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

STYLES = ("-", "--", ":", "-.")


def panels(history):
    # (title, [(values, label)]) of every panel, from what the run logged; values is None for anything it did not log.
    val, train = history.results.get("val", {}), history.results.get("train", {})
    names = history.searches()
    first = names[0]
    def series(results, search, metric):
        return results.get(search, {}).get(metric)
    return [
        ("loss", [(history.loss, "train (augmented)"), (history.val_loss, "val")]),
        (f"{first} R@1 (%)", [(series(val, first, "R@1"), "val"), (series(train, first, "R@1"), "train (subset)")]),
        ("R@1 (%), val", [(series(val, name, "R@1"), name) for name in names]),
        ("R@10 (%), val", [(series(val, name, "R@10"), name) for name in names]),
        ("MRR, val", [(series(val, name, "MRR"), name) for name in names]),
        ("median rank, val", [(series(val, name, "median rank"), name) for name in names]),
        *((f"{first} {name}, val", [(series(val, first, f"own {name}"), "own target"), (series(val, first, f"other {name}"), "others")])
          for name in ("cos", "manhattan", "euclidean", "mahalanobis")),
        ("class P@10 (%), val, average over classes", [(series(val, name, "class P@10"), name) for name in names]),
        ("learned temperature", [(values, pair) for pair, values in history.temperatures.items()]),
        ("learning rate", [(history.lr, "learning rate")]),
    ]


def plot_runs(runs, output_file):
    # runs are runs.run.Results. One run gets a colour per line; several get a colour per run, with line styles telling the curves apart.
    figure = Figure(figsize=(22, 13))
    axes = figure.subplots(3, 5).flatten()
    titles = None
    for run_index, run in enumerate(runs):
        history = run.history()
        if history is None:
            continue
        run_panels = panels(history)
        titles = titles or [title for title, _ in run_panels]
        for axis, (_, lines) in zip(axes, run_panels):
            for line_index, (values, label) in enumerate(lines):
                if values is None:
                    continue
                colour = f"C{run_index}" if len(runs) > 1 else f"C{line_index}"
                style = STYLES[line_index % len(STYLES)] if len(runs) > 1 else "-"
                seen = label in axis.get_legend_handles_labels()[1]
                axis.plot(history.epochs, values, style, color=colour, linewidth=1.4, label=None if seen else label)
        # The best epoch, by the first search's val R@1.
        values = run_panels[1][1][0][0]
        best = max(range(len(history.epochs)), key=lambda row: values[row])
        colour = f"C{run_index}" if len(runs) > 1 else "C0"
        axes[1].plot(history.epochs[best], values[best], "o", color=colour)
        axes[1].annotate(f"{values[best]:.1f} (epoch {history.epochs[best]})", (history.epochs[best], values[best]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color=colour)
    for axis in axes[len(titles or []):]:
        axis.set_visible(False)
    for axis, title in zip(axes, titles or []):
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        handles = len(axis.get_legend_handles_labels()[0])
        if handles > 1 or (handles and len(runs) > 1):
            axis.legend(fontsize=7, frameon=False)
    if len(runs) > 1:
        handles = [Line2D([], [], color=f"C{index}", linewidth=2, label=str(run.folder)) for index, run in enumerate(runs)]
        figure.legend(handles=handles, loc="upper center", ncol=4, fontsize=9, frameon=False)
        figure.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        figure.suptitle(f"{runs[0].folder} ({runs[0].setup_name() or 'unknown setup'})", fontsize=11, color="grey")
        figure.tight_layout()
    figure.savefig(output_file, dpi=110)


def plot_run(run):
    # The curves of one run, as training_curves.png in its folder; returns the file.
    output_file = run.folder / "training_curves.png"
    plot_runs([run], output_file)
    return output_file


def plot_confusion(matrix, class_names, output_file, title):
    # matrix from runs.evaluation.Search.confusion: rows are the class of the query's image, columns the classes of its top-10 results (%).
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
