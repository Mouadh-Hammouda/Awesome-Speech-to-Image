import textwrap

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

GRID_ROWS, GRID_COLUMNS = 2, 5
THUMBNAIL_SIZE = 256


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


def show_results(axes, data, images, scores, correct=None):
    # Square thumbnails of some images of a Split, with rank and score above and the image's first caption below.
    # The image at index correct, if shown, is framed and titled in green.
    clear(axes)
    for rank, (axis, image, score) in enumerate(zip(axes.flat, images, scores), start=1):
        axis.imshow(ImageOps.fit(Image.open(data.image_files[image]).convert("RGB"), (THUMBNAIL_SIZE, THUMBNAIL_SIZE)))
        hit = image == correct
        axis.set_title(f"#{rank}   {score:.3f}" + ("   correct" if hit else ""), fontsize=10, fontweight="bold" if rank == 1 or hit else "normal", color="green" if hit else "black")
        if hit:
            axis.axis("on")
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_color("green")
                spine.set_linewidth(4)
        texts = data.image_texts(image)
        axis.text(0.5, -0.03, textwrap.fill(texts[0] if texts else "", 38), transform=axis.transAxes, ha="center", va="top", fontsize=7.5, color="dimgray")


def set_status(figure, text):
    # Shows a message at the top and redraws at once, also inside a long-running callback.
    figure.suptitle(text, fontsize=14)
    figure.canvas.draw()
    figure.canvas.flush_events()
