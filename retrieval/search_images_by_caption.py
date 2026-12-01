import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 retrieval/search_images_by_caption.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, TextBox
from models.caption_text_encoder import CaptionTextEncoder
from retrieval.caption_retrieval import device, embed_split, load_image_encoder
from retrieval.result_grid import image_captions, make_window, set_status, show_results

SEARCH_SPLITS = ("val", "train")
TOP_K = 10


@torch.no_grad()
def find_matches(caption, text_encoder, image_embeddings):
    # The TOP_K best images for a typed caption and their cosine scores, as in val evaluation.
    scores = text_encoder.embed([caption]).to(device) @ image_embeddings.T
    top_scores, top_images = scores[0].topk(min(TOP_K, len(image_embeddings)))
    return top_images.tolist(), top_scores.tolist()


def load_split(image_encoder, split):
    # Image files, image embeddings, and captions of a split.
    return *embed_split(image_encoder, split), image_captions(split)


def main():
    # A window with a caption box: type a caption, press Enter, and the closest images are shown.
    print("Loading model...", flush=True)
    image_encoder = load_image_encoder()
    text_encoder = CaptionTextEncoder(device)
    embedded_splits = {SEARCH_SPLITS[0]: load_split(image_encoder, SEARCH_SPLITS[0])}

    figure, axes = make_window("Caption search", "Type a caption below and press Enter")
    split_buttons = RadioButtons(figure.add_axes([0.01, 0.02, 0.07, 0.11]), SEARCH_SPLITS)
    text_box = TextBox(figure.add_axes([0.14, 0.05, 0.84, 0.06]), "Caption ", textalignment="left")
    text_box.text_disp.set_fontsize(13)

    def search(typed_caption):
        # Ranks the chosen split's images for the typed caption.
        caption = typed_caption.strip()
        if not caption:
            return
        split = split_buttons.value_selected
        image_files, image_embeddings, captions = embedded_splits[split]
        top_images, top_scores = find_matches(caption, text_encoder, image_embeddings)
        show_results(axes, [image_files[image] for image in top_images], top_scores, captions)
        set_status(figure, f"{split}: {caption}")

    def change_split(split):
        # Loads a split the first time it is chosen, then repeats the search there.
        if split not in embedded_splits:
            set_status(figure, f"Loading {split} images...")
            embedded_splits[split] = load_split(image_encoder, split)
            set_status(figure, f"{split} ready, type a caption below and press Enter")
        search(text_box.text)
        text_box.begin_typing()

    text_box.on_submit(search)
    split_buttons.on_clicked(change_split)
    text_box.begin_typing()
    plt.show()


if __name__ == "__main__":
    main()
