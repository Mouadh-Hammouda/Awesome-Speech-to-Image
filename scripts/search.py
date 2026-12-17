"""Image search windows: python3 -m scripts.search speech (hold to talk, or play a random spoken caption) or caption (type a caption)."""

import argparse
import faulthandler
import random
import signal
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import sounddevice
import torch
import torchaudio
from matplotlib.widgets import Button, RadioButtons, TextBox
from PIL import Image, ImageOps

from core.dataset.audio import HOP_LENGTH, MAX_FRAMES, SAMPLE_RATE
from core.runs.run import load_trained

# The training setup to search by speech with: any with an audio and an image encoder.
SPEECH_SETUP = "search"
# The training setup to search by caption with: any with a text and an image encoder, e.g. image or search.
CAPTION_SETUP = "image"
SEARCH_SPLITS = ("val", "train")
TOP_K = 10
# Recordings with less speech than this are not searched.
MIN_SECONDS = 0.3
# Frames quieter than this share of the loudest one are silence.
SILENCE_THRESHOLD = 0.05
SILENCE_FRAME_SECONDS = 0.02
GRID_ROWS, GRID_COLUMNS = 2, 5
THUMBNAIL_SIZE = 256


def speech_seconds(audio):
    # From the first to the last loud frame. The recording itself is searched whole, silence included: the SpokenCOCO
    # clips the audio CNN learned from keep theirs, and trimming cut soft sounds and moved the query far between takes.
    frame = int(SILENCE_FRAME_SECONDS * SAMPLE_RATE)
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)
    if len(frames) == 0:
        return 0.0
    loudness = frames.pow(2).mean(dim=1).sqrt()
    loud = (loudness > SILENCE_THRESHOLD * loudness.max()).nonzero().flatten()
    return (int(loud[-1]) + 1 - int(loud[0])) * frame / SAMPLE_RATE


class Recorder:
    def __init__(self):
        self.sample_rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
        self.chunks = []
        self.stream = None

    def start(self):
        self.chunks = []
        self.stream = sounddevice.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=lambda data, *_: self.chunks.append(data.copy()))
        self.stream.start()

    def stop(self):
        # Returns the mono recording at SAMPLE_RATE.
        self.stream.stop()
        self.stream.close()
        self.stream = None
        if not self.chunks:
            return torch.zeros(0)
        audio = torch.from_numpy(np.concatenate(self.chunks)[:, 0])
        return torchaudio.functional.resample(audio, self.sample_rate, SAMPLE_RATE)


class ImageIndex:
    # A split is embedded (or read from the run's embeddings cache) the first time it is searched or loaded.
    def __init__(self, run):
        self.run = run
        self.splits = {}

    def loaded(self, split):
        return split in self.splits

    @torch.no_grad()
    def load(self, split):
        # The Split of the images the model was trained on (all of them for None), and their unit embeddings.
        if split not in self.splits:
            self.splits[split] = self.run.embedded(split, "image")
        return self.splits[split]

    @torch.no_grad()
    def search(self, query, split, k):
        # The Split, and the k images closest to a unit query embedding with their cosine scores, best first.
        data, embeddings = self.load(split)
        top_scores, top_images = (embeddings @ query.to(embeddings.device)).topk(min(k, len(embeddings)))
        return data, top_images.tolist(), top_scores.tolist()

    @torch.no_grad()
    def rank(self, query, split, image):
        # The rank, from 1, of one image of a split for a unit query embedding.
        _, embeddings = self.load(split)
        scores = embeddings @ query.to(embeddings.device)
        return int((scores > scores[image]).sum()) + 1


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


def show_status(figure, text):
    # Shows a message at the top and redraws at once, also inside a long-running callback.
    figure.suptitle(text, fontsize=14)
    figure.canvas.draw()
    figure.canvas.flush_events()


def main():
    # If a window freezes, `kill -USR1 <pid>` prints every thread's stack here, even while stuck in native code.
    faulthandler.register(signal.SIGUSR1, all_threads=True)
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
    run = load_trained(SPEECH_SETUP)
    model = run.model
    # Fetched the first time each split is selected, so startup only pays for the first one.
    index = ImageIndex(run)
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
        audio = recorder.stop()
        seconds = speech_seconds(audio)
        if seconds < MIN_SECONDS:
            set_status("Too short or too quiet, hold the button while you speak")
            return
        set_status("Searching...")

        def finish():
            last_speech[0] = model.embed_query("audio", audio)
            last_caption[0] = None
            search()
            cropped = f" (only the first {MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE:.0f} s of the recording is used)" if len(audio) / SAMPLE_RATE > MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE else ""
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
    run = load_trained(CAPTION_SETUP)
    model = run.model
    index = ImageIndex(run)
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
        show_status(figure, f"{split}: {caption}")

    def change_split(split):
        # Loads a split the first time it is chosen, then repeats the search there.
        if not index.loaded(split):
            show_status(figure, f"Loading {split} images...")
            index.load(split)
            show_status(figure, f"{split} ready, type a caption below and press Enter")
        search(text_box.text)
        text_box.begin_typing()

    text_box.on_submit(search)
    split_buttons.on_clicked(change_split)
    text_box.begin_typing()
    plt.show()


if __name__ == "__main__":
    main()
