import csv
import textwrap

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from common import DATA_DIR

GRID_ROWS, GRID_COLUMNS = 2, 5
THUMBNAIL_SIZE = 256


def image_captions(split):
    # The first caption of every image of a split, keyed by image id, shown under the results.
    captions = {}
    with open(DATA_DIR / f"{split}_meta.csv", newline="") as file:
        for row in csv.DictReader(file):
            captions.setdefault(row["image_id"], row["caption"].capitalize())
    return captions


def make_window(title, prompt):
    # A window with the empty result grid and room at the bottom for the controls.
    figure, axes = plt.subplots(GRID_ROWS, GRID_COLUMNS, figsize=(16, 9))
    figure.canvas.manager.set_window_title(title)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.18, wspace=0.04, hspace=0.32)
    clear(axes)
    figure.suptitle(prompt, fontsize=14)
    return figure, axes


def clear(axes):
    # Empties every cell of the grid.
    for axis in axes.flat:
        axis.clear()
        axis.axis("off")


def show_results(axes, image_files, scores, captions):
    # Square thumbnails with rank and score above and one of the image's own captions below.
    clear(axes)
    for rank, (axis, image_file, score) in enumerate(zip(axes.flat, image_files, scores), start=1):
        axis.imshow(ImageOps.fit(Image.open(image_file).convert("RGB"), (THUMBNAIL_SIZE, THUMBNAIL_SIZE)))
        axis.set_title(f"#{rank}   {score:.3f}", fontsize=10, fontweight="bold" if rank == 1 else "normal")
        axis.text(0.5, -0.03, textwrap.fill(captions.get(image_file.stem, ""), 38), transform=axis.transAxes, ha="center", va="top", fontsize=7.5, color="dimgray")


def set_status(figure, text):
    # Shows a message at the top and redraws at once, also inside a long-running callback.
    figure.suptitle(text, fontsize=14)
    figure.canvas.draw()
    figure.canvas.flush_events()
