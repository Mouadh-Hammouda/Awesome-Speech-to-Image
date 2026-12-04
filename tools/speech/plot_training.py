import csv
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/speech/plot_training.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from matplotlib.figure import Figure
from common import speech_model_file

PANELS = [
    ("loss", [("val loss", "val", "-"), ("train loss", "train (2,000 images' clips)", "--"), ("loss", "train, during training (augmented)", ":")]),
    ("speech -> caption R@1 (%)", [("val R@1", "val", "-"), ("train R@1", "train (2,000 images' clips)", "--")]),
    ("speech -> caption R@k (%), val", [("val R@1", "R@1", "-"), ("val R@5", "R@5", "--"), ("val R@10", "R@10", ":")]),
    ("speech -> caption MRR", [("val MRR", "val", "-"), ("train MRR", "train", "--")]),
    ("cosine to the own caption vector", [("val cos", "val", "-"), ("train cos", "train", "--")]),
    ("median rank of the own caption, val", [("val median rank", "median rank", "-")]),
    ("learned temperature", [("temperature", "temperature", "-")]),
    ("learning rate", [("lr", "learning rate", "-")]),
]


def plot_speech_run(folder):
    # Draws every logged metric of a speech run into training_curves.png in its folder.
    with open(Path(folder) / "speech_metrics.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    metrics = {key: [float(row[key]) for row in rows] for key in rows[0]}
    figure = Figure(figsize=(20, 9))
    for axis, (title, lines) in zip(figure.subplots(2, 4).flatten(), PANELS):
        for index, (key, label, style) in enumerate(lines):
            if key in metrics:
                axis.plot(metrics["epoch"], metrics[key], style, color=f"C{index}", linewidth=1.4, label=label)
        if title == "speech -> caption R@1 (%)":
            best = max(range(len(rows)), key=lambda row: metrics["val R@1"][row])
            axis.plot(metrics["epoch"][best], metrics["val R@1"][best], "o", color="C0")
            axis.annotate(f"{metrics['val R@1'][best]:.1f} (epoch {metrics['epoch'][best]:.0f})", (metrics["epoch"][best], metrics["val R@1"][best]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="C0")
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
        if len(lines) > 1:
            axis.legend(fontsize=7, frameon=False)
    figure.suptitle(str(folder), fontsize=11, color="grey")
    figure.tight_layout()
    figure.savefig(Path(folder) / "training_curves.png", dpi=110)


if __name__ == "__main__":
    plot_speech_run(speech_model_file().parent)
    print(f"wrote {speech_model_file().parent / 'training_curves.png'}")
