"""Image search windows: python3 -m scripts.search speech (hold to talk, or play a random spoken caption) or caption (type a caption)."""

import argparse
import random

import matplotlib.pyplot as plt
import torch
from matplotlib.widgets import Button, RadioButtons, TextBox
from core.dataset.audio import HOP_LENGTH, MAX_FRAMES, SAMPLE_RATE
from core.runs.run import load_trained
from core.search.image_index import ImageIndex
from core.search.microphone import Recorder, trim_silence
from core.search.result_grid import make_window, set_status, show_results

# The training setup to search by speech with: any with an audio and an image encoder, e.g. speech_to_image_tuned.
SPEECH_SETUP = "speech_to_image"
# The training setup to search by caption with: any with a text and an image encoder, e.g. image_resnet or speech_to_image.
CAPTION_SETUP = "image_to_caption"
# The classes that model was trained on, which are also the images searched; None is every image.
MODEL_CLASSES = None
SEARCH_SPLITS = ("val", "train")
TOP_K = 10
# Shorter or quieter recordings are not searched.
MIN_SECONDS = 0.3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("by", choices=("speech", "caption"), help="search by holding a button and talking, or by typing a caption")
    if parser.parse_args().by == "speech":
        speech_search()
    else:
        caption_search()


def speech_search():
    # A window with a button: hold it and describe a picture, release, and the closest images are shown.
    # A second button searches with a random spoken caption of the split instead, and marks the image it describes.
    print("Loading model and images...", flush=True)
    model = load_trained(SPEECH_SETUP, MODEL_CLASSES)
    # Fetched the first time each split is selected, so startup only pays for the first one.
    index = ImageIndex(model)
    index.load(SEARCH_SPLITS[0])
    recorder = Recorder()
    # The last query's embedding, and for a random caption its split and the index of the image it describes.
    last_speech = [None]
    last_caption = [None]

    figure, axes = make_window("Speech search", "")
    split_buttons = RadioButtons(figure.add_axes([0.01, 0.02, 0.07, 0.11]), SEARCH_SPLITS)
    record_axis = figure.add_axes([0.35, 0.03, 0.3, 0.09])
    record_axis.set_xticks([])
    record_axis.set_yticks([])
    record_label = record_axis.text(0.5, 0.5, "Hold to talk", ha="center", va="center", fontsize=16, transform=record_axis.transAxes)
    random_button = Button(figure.add_axes([0.68, 0.03, 0.15, 0.09]), "Random caption")
    random_button.label.set_fontsize(14)

    def set_status(text, button_colour="lightgrey", button_text="Hold to talk"):
        # Redraws once the event handler returns: forcing a redraw inside a click can leave the macOS window unresponsive.
        figure.suptitle(text, fontsize=14)
        record_axis.set_facecolor(button_colour)
        record_label.set_text(button_text)
        figure.canvas.draw_idle()

    pending_timers = []

    def run_soon(task):
        # Slow work runs after the handler returns, so the window can show the status first and keep taking clicks.
        timer = figure.canvas.new_timer(interval=50)
        timer.single_shot = True
        timer.add_callback(lambda: (pending_timers.remove(timer), task()))
        pending_timers.append(timer)
        timer.start()

    def search():
        split = split_buttons.value_selected
        correct = last_caption[0][1] if last_caption[0] and last_caption[0][0] == split else None
        show_results(axes, *index.search(last_speech[0], split, TOP_K), correct=correct)

    def on_press(event):
        if event.inaxes is record_axis and recorder.stream is None:
            recorder.start()
            set_status("Recording... release to search", "salmon", "Recording")

    def on_release(event):
        if recorder.stream is None:
            return
        audio = trim_silence(recorder.stop())
        seconds = len(audio) / SAMPLE_RATE
        if seconds < MIN_SECONDS:
            set_status("Too short or too quiet, hold the button while you speak")
            return
        set_status("Searching...")

        def finish():
            last_speech[0] = model.embed_query("audio", audio)
            last_caption[0] = None
            search()
            cropped = f" (only the first {MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE:.0f} s is used)" if seconds > MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE else ""
            set_status(f"{split_buttons.value_selected}: best matches for {seconds:.1f} s of speech{cropped}")

        run_soon(finish)

    def random_caption(_):
        split = split_buttons.value_selected
        set_status("Searching...")

        def finish():
            data, _ = index.load(split)
            row = random.randrange(data.count("audio"))
            image = int(data.caption_images[row])
            last_speech[0] = model.embed_all("audio", data, torch.tensor([row]))[0]
            last_caption[0] = (split, image)
            search()
            set_status(f'{split}: "{data.texts[row]}"\ncorrect image at rank {index.rank(last_speech[0], split, image)} of {len(data.image_ids):,}')

        run_soon(finish)

    def change_split(split):
        def finish():
            index.load(split)
            if last_speech[0] is None:
                set_status(f"Searching {split} images, hold the button and describe a picture")
            else:
                search()
                set_status(f"{split}: best matches for the last {'recording' if last_caption[0] is None else 'caption'}")

        set_status(f"Loading {split} images...")
        run_soon(finish)

    figure.canvas.mpl_connect("button_press_event", on_press)
    figure.canvas.mpl_connect("button_release_event", on_release)
    split_buttons.on_clicked(change_split)
    random_button.on_clicked(random_caption)
    set_status(f"Searching {SEARCH_SPLITS[0]} images, hold the button and describe a picture, or pick a random caption")
    plt.show()


def caption_search():
    # A window with a caption box: type a caption, press Enter, and the closest images are shown.
    print("Loading model...", flush=True)
    model = load_trained(CAPTION_SETUP, MODEL_CLASSES)
    index = ImageIndex(model)
    index.load(SEARCH_SPLITS[0])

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
        show_results(axes, *index.search(model.embed_query("text", caption), split, TOP_K))
        set_status(figure, f"{split}: {caption}")

    def change_split(split):
        # Loads a split the first time it is chosen, then repeats the search there.
        if not index.loaded(split):
            set_status(figure, f"Loading {split} images...")
            index.load(split)
            set_status(figure, f"{split} ready, type a caption below and press Enter")
        search(text_box.text)
        text_box.begin_typing()

    text_box.on_submit(search)
    split_buttons.on_clicked(change_split)
    text_box.begin_typing()
    plt.show()


if __name__ == "__main__":
    main()
