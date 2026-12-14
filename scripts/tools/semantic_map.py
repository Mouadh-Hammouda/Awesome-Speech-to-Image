"""Semantic map: text captions (x) and an encoder's embeddings (o) in one 2-D map, coloured by class; hovering shows the photo
or sentence. python3 -m scripts.tools.semantic_map image (the image CNN) or speech (the audio CNN)."""

import argparse
import signal
import textwrap

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage, TextArea, VPacker
from PIL import Image
from core.dataset.classes import CLASSES
from core.runs.run import load_trained

SPLIT = "val"
# The training setup whose image encoder to map, e.g. image_resnet.
IMAGE_SETUP = "image_to_caption"
# The training setup whose audio encoder to map, e.g. speech_to_image_tuned.
SPEECH_SETUP = "speech_to_caption"
# None shows every class.
MAP_CLASSES = ("CAT", "DOG", "PIZZA", "PLANE", "CAR")
# Each o is placed among this many of its closest text captions.
NEIGHBOURS = 10
# "tsne" or "pca".
METHOD = "tsne"
PERPLEXITY = 30
HOVER_PIXELS = 6
THUMBNAIL_SIZE = 200
TOOLTIP_OFFSET = 160
# Characters per line in the hover box.
TEXT_WIDTH = 45
HOVER_CAPTIONS = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=("image", "speech"), help="the encoder whose embeddings are mapped")
    if parser.parse_args().encoder == "image":
        image_map()
    else:
        speech_map()


def map_classes():
    class_names = list(MAP_CLASSES or CLASSES)
    unknown = [name for name in class_names if name not in CLASSES]
    if unknown:
        raise SystemExit(f"MAP_CLASSES {unknown} are not in core.dataset.classes.CLASSES ({', '.join(CLASSES)})")
    return class_names


def image_map():
    # Text captions and images of a few classes in one map; hovering shows the photo and captions.
    class_names = map_classes()
    run = load_trained(IMAGE_SETUP)
    data, image_embeddings = run.embedded(SPLIT, "image")
    output_file = run.output_file("image", f"{SPLIT}_semantic_map.png")

    image_classes = [data.main_class_name(image) for image in range(len(data.image_ids))]
    kept = [image for image, name in enumerate(image_classes) if name in class_names]
    if not kept:
        raise SystemExit(f"No {SPLIT} images have a clear class among {', '.join(class_names)}")
    caption_rows = [row for image in kept for row in data.image_rows[image]]
    caption_images = data.caption_images[caption_rows].tolist()
    caption_texts = [data.texts[row] for row in caption_rows]

    image_colours = [class_names.index(image_classes[image]) for image in kept]
    caption_colours = [class_names.index(image_classes[image]) for image in caption_images]
    image_texts = ["\n".join(data.image_texts(image)[:HOVER_CAPTIONS]) for image in kept]
    show_map(image_embeddings[kept].cpu().float(), data.captions[caption_rows], image_colours, caption_colours, class_names, "images",
             f"{SPLIT}: x = text caption, o = image embedded by the CNN", output_file, image_texts + caption_texts,
             photos=[data.image_files[image] for image in kept + caption_images])


def speech_map():
    # Text captions and spoken captions of a few classes in one map; hovering shows the sentence.
    class_names = map_classes()
    run = load_trained(SPEECH_SETUP)
    model, data, output_file = run.model, run.split(SPLIT), run.output_file("audio", f"{SPLIT}_semantic_map.png")
    names = [data.main_class_name(image) for image in data.caption_images.tolist()]
    rows = [row for row, name in enumerate(names) if name in class_names]

    embeddings = model.embed_all("audio", data, torch.tensor(rows)).cpu().float()
    colours = [class_names.index(names[row]) for row in rows]
    texts = [data.texts[row] for row in rows]
    show_map(embeddings, data.captions[rows], colours, colours, class_names, "clips", f"{SPLIT}: x = text caption, o = spoken caption embedded by the audio CNN",
             output_file, [f"Spoken: {text}" for text in texts] + [f"Text: {text}" for text in texts])


def show_map(embeddings, caption_vectors, colours, caption_colours, class_names, what, title, output_file, hover_texts, photos=None):
    # Maps the captions, places each embedding among its closest ones, saves the map, and opens it with a hover box per point
    # (the embeddings' points first, then the captions').
    print(f"projecting {len(caption_vectors):,} captions with {METHOD}...", flush=True)
    caption_positions = project(centred(caption_vectors))
    positions = place_near(embeddings, caption_vectors, caption_positions)
    figure, axis = plt.subplots(figsize=(10, 9))
    handles = draw_map(axis, caption_positions, np.array(caption_colours), positions, np.array(colours), class_names, what)
    axis.set_title(title, fontsize=12)
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    figure.suptitle(f"each o sits among the {NEIGHBOURS} captions shown here that are closest to it\n({output_file.parent})", fontsize=9, color="grey")
    figure.tight_layout(rect=(0, 0.07, 1, 0.98))
    figure.savefig(output_file, dpi=150)
    print(f"wrote {output_file}")
    show_on_hover(figure, axis, np.concatenate([positions, caption_positions]), hover_texts, photos)
    wake_timer = close_on_ctrl_c(figure)
    plt.show()
    wake_timer.stop()

def centred(embeddings):
    # Removes the part all embeddings share, so the differences between them stand out.
    return F.normalize(embeddings - embeddings.mean(dim=0), dim=-1)


def project(points):
    if METHOD == "pca":
        centred_points = points - points.mean(dim=0)
        _, _, components = torch.pca_lowrank(centred_points, q=2, center=False)
        return (centred_points @ components).numpy()
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        raise SystemExit("t-SNE needs scikit-learn: pip install scikit-learn (or set METHOD = \"pca\")")
    return TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", random_state=0).fit_transform(points.numpy())


def place_near(embeddings, caption_vectors, caption_positions):
    # Puts each embedding at the median position of the captions closest to it by cosine, as in retrieval.
    nearest = (embeddings @ caption_vectors.T).topk(NEIGHBOURS, dim=1).indices.numpy()
    return np.median(caption_positions[nearest], axis=1)


def draw_map(axis, caption_positions, caption_colours, positions, colours_of, class_names, what):
    # Faint x for the text captions, o for the CNN's embeddings on top; returns the legend entries.
    colours = plt.get_cmap("tab10").colors
    handles = []
    for index, name in enumerate(class_names):
        colour = colours[index % len(colours)]
        captions = caption_positions[caption_colours == index]
        axis.scatter(*captions.T, marker="x", s=18, linewidths=0.8, alpha=0.35, color=colour, zorder=1)
        axis.scatter(*positions[colours_of == index].T, marker="o", s=24, edgecolors="black", linewidths=0.4, color=colour, zorder=2)
        # The class name at the middle of its captions.
        label = axis.text(*np.median(captions, axis=0), name, color=colour, fontsize=12, fontweight="bold", ha="center", va="center", zorder=3)
        label.set_path_effects([path_effects.withStroke(linewidth=3, foreground="white")])
        handles.append(Line2D([], [], marker="o", linestyle="", color=colour, label=f"{name} ({int((colours_of == index).sum())} {what})"))
    handles.append(Line2D([], [], marker="x", linestyle="", color="grey", label="x: text caption"))
    handles.append(Line2D([], [], marker="o", linestyle="", color="grey", markeredgecolor="black", label="o: CNN output"))
    axis.set_xticks([])
    axis.set_yticks([])
    for side in axis.spines.values():
        side.set_visible(False)
    return handles


def close_on_ctrl_c(figure):
    # The window's event loop hides Ctrl+C from Python; a periodic timer lets the handler run and close the window.
    signal.signal(signal.SIGINT, lambda *_: plt.close(figure))
    timer = figure.canvas.new_timer(interval=200)
    timer.add_callback(lambda: None)
    timer.start()
    return timer


def show_on_hover(figure, axis, positions, texts, image_files=None):
    # A box next to the hovered point with its text, below the photo if image files are given.
    text = TextArea("", textprops={"fontsize": 9})
    thumbnail = OffsetImage(np.zeros((1, 1, 3)), zoom=1)
    box = text if image_files is None else VPacker(children=[thumbnail, text], align="center", pad=0, sep=6)
    tooltip = AnnotationBbox(box, (0, 0), xybox=(TOOLTIP_OFFSET, TOOLTIP_OFFSET), boxcoords="offset points", zorder=5)
    tooltip.set_visible(False)
    axis.add_artist(tooltip)
    limits = (axis.get_xlim(), axis.get_ylim())
    # A box without a photo is low, so it can sit closer to its point.
    height_offset = 40 if image_files is None else TOOLTIP_OFFSET

    def on_move(event):
        if event.inaxes is not axis:
            return
        distances = np.linalg.norm(axis.transData.transform(positions) - (event.x, event.y), axis=1)
        nearest = int(distances.argmin())
        visible = bool(distances[nearest] <= HOVER_PIXELS)
        tooltip.set_visible(visible)
        if visible:
            text.set_text("\n".join(textwrap.fill(line, TEXT_WIDTH) for line in texts[nearest].split("\n")))
            if image_files is not None:
                image = Image.open(image_files[nearest]).convert("RGB")
                image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE))
                thumbnail.set_data(np.asarray(image))
            x, y = positions[nearest]
            tooltip.xy = (x, y)
            # Open towards the centre so the box stays on screen.
            right, top = x > np.mean(limits[0]), y > np.mean(limits[1])
            tooltip.xybox = (-TOOLTIP_OFFSET if right else TOOLTIP_OFFSET, -height_offset if top else height_offset)
        figure.canvas.draw_idle()

    figure.canvas.mpl_connect("motion_notify_event", on_move)


if __name__ == "__main__":
    main()
