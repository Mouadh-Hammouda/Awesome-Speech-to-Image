import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 retrieval/search_images_by_speech.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons
from common import MAX_FRAMES, HOP_LENGTH, SAMPLE_RATE
from retrieval.caption_retrieval import embed_split
from retrieval.result_grid import image_captions, make_window, show_results
from retrieval.speech_retrieval import Recorder, embed_speech, trim_silence
from training.model import load_trained

# The training setup whose model to search with: any with an audio and an image encoder, e.g. speech_to_image_tuned.
MODEL_SETUP = "speech_to_image"
# The classes that model was trained on, which are also the images searched; None is every image.
MODEL_CLASSES = None
SEARCH_SPLITS = ("val", "train")
TOP_K = 10
MIN_SECONDS = 0.3


def load_split(model, split):
    # Image files, image embeddings, and captions of a split.
    return *embed_split(model, split), image_captions(split)


def main():
    print("Loading model and images...", flush=True)
    model = load_trained(MODEL_SETUP, MODEL_CLASSES)
    # Fetched the first time each split is selected, so startup only pays for the first one.
    embedded_splits = {SEARCH_SPLITS[0]: load_split(model, SEARCH_SPLITS[0])}
    recorder = Recorder()
    last_speech = [None]

    figure, axes = make_window("Speech search", "")
    split_buttons = RadioButtons(figure.add_axes([0.01, 0.02, 0.07, 0.11]), SEARCH_SPLITS)
    record_axis = figure.add_axes([0.35, 0.03, 0.3, 0.09])
    record_axis.set_xticks([])
    record_axis.set_yticks([])
    record_label = record_axis.text(0.5, 0.5, "Hold to talk", ha="center", va="center", fontsize=16, transform=record_axis.transAxes)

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
        image_files, image_embeddings, captions = embedded_splits[split_buttons.value_selected]
        scores = image_embeddings @ last_speech[0]
        top_scores, top_images = scores.topk(min(TOP_K, len(image_embeddings)))
        show_results(axes, [image_files[image] for image in top_images.tolist()], top_scores.tolist(), captions)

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
            last_speech[0] = embed_speech(model, audio)
            search()
            cropped = f" (only the first {MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE:.0f} s is used)" if seconds > MAX_FRAMES * HOP_LENGTH / SAMPLE_RATE else ""
            set_status(f"{split_buttons.value_selected}: best matches for {seconds:.1f} s of speech{cropped}")

        run_soon(finish)

    def change_split(split):
        def finish():
            if split not in embedded_splits:
                embedded_splits[split] = load_split(model, split)
            if last_speech[0] is None:
                set_status(f"Searching {split} images, hold the button and describe a picture")
            else:
                search()
                set_status(f"{split}: best matches for the last recording")

        set_status(f"Loading {split} images...")
        run_soon(finish)

    figure.canvas.mpl_connect("button_press_event", on_press)
    figure.canvas.mpl_connect("button_release_event", on_release)
    split_buttons.on_clicked(change_split)
    set_status(f"Searching {SEARCH_SPLITS[0]} images, hold the button and describe a picture")
    plt.show()


if __name__ == "__main__":
    main()
