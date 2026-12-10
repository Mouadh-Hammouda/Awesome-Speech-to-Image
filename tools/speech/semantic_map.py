import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/speech/semantic_map.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import matplotlib.pyplot as plt
from common import CLASSES
from data_processing.dataset import Split
from training.model import load_trained
from tools.image.semantic_map import METHOD, NEIGHBOURS, centred, close_on_ctrl_c, draw_map, place_near, project, show_on_hover

SPLIT = "val"
# The training setup whose audio encoder to look at, e.g. speech_to_image_tuned.
MODEL_SETUP = "speech_to_caption"
# None shows every class.
MAP_CLASSES = ("CAT", "DOG", "PIZZA", "PLANE", "CAR")


def main():
    # Text captions and spoken captions of a few classes in one map; hovering shows the sentence.
    class_names = list(MAP_CLASSES or CLASSES)
    data, model = Split(SPLIT), load_trained(MODEL_SETUP)
    clip_classes = data.image_main_classes[data.caption_images].tolist()
    names = [list(CLASSES)[index] if index < len(CLASSES) else None for index in clip_classes]
    rows = [row for row, name in enumerate(names) if name in class_names]

    embeddings = model.embed_all("audio", data, torch.tensor(rows)).cpu().float()
    caption_vectors = data.captions[rows]
    print(f"projecting {len(rows):,} captions with {METHOD}...", flush=True)
    caption_positions = project(centred(caption_vectors))
    positions = place_near(embeddings, caption_vectors, caption_positions)
    colours_of = np.array([class_names.index(names[row]) for row in rows])

    figure, axis = plt.subplots(figsize=(10, 9))
    handles = draw_map(axis, caption_positions, colours_of, positions, colours_of, class_names, "clips")
    axis.set_title(f"{SPLIT}: x = text caption, o = spoken caption embedded by the audio CNN", fontsize=12)
    figure.legend(handles=handles, loc="lower center", ncol=4, fontsize=9, frameon=False)
    figure.suptitle(f"each o sits among the {NEIGHBOURS} captions shown here that are closest to it\n({model.sources['audio']})", fontsize=9, color="grey")
    figure.tight_layout(rect=(0, 0.07, 1, 0.98))
    output_file = model.sources["audio"].with_name(f"{SPLIT}_semantic_map.png")
    figure.savefig(output_file, dpi=150)
    print(f"wrote {output_file}")

    texts = [data.texts[row] for row in rows]
    hover_texts = [f"Spoken: {text}" for text in texts] + [f"Text: {text}" for text in texts]
    show_on_hover(figure, axis, np.concatenate([positions, caption_positions]), hover_texts)
    wake_timer = close_on_ctrl_c(figure)
    plt.show()
    wake_timer.stop()


if __name__ == "__main__":
    main()
