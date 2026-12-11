"""Prepares the data under data/: python3 -m scripts.prepare runs every step whose files are not there yet, in order;
python3 -m scripts.prepare <step> runs that one step even if its files exist."""

import argparse
import importlib

from core.dataset.layout import AUDIO, CAPTIONS, DOWNLOAD, IMAGES, METADATA, REDUCED_CAPTIONS, SPLITS, Layout

LAYOUT = Layout()


def outputs(step):
    # The files a step writes; once all of them exist the step is done.
    per_split = {
        DOWNLOAD: lambda split: [LAYOUT.spoken_coco(split)],
        METADATA: lambda split: [LAYOUT.metadata(split)],
        IMAGES: lambda split: [LAYOUT.image_ids(split), LAYOUT.images(split)],
        CAPTIONS: lambda split: [LAYOUT.full_captions(split)],
        REDUCED_CAPTIONS: lambda split: [LAYOUT.captions(split)],
        AUDIO: lambda split: list(LAYOUT.audio(split)),
    }[step]
    shared = {CAPTIONS: [LAYOUT.caption_mean], REDUCED_CAPTIONS: [LAYOUT.caption_pca]}.get(step, [])
    return [file for split in SPLITS for file in per_split(split)] + shared


STEPS = [DOWNLOAD, METADATA, IMAGES, CAPTIONS, REDUCED_CAPTIONS, AUDIO]


def run(step):
    print(f"== {step}", flush=True)
    importlib.import_module(f"scripts.prepare.{step}").main()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?", choices=STEPS, help="run only this step")
    step = parser.parse_args().step
    if step:
        run(step)
        return
    for step in STEPS:
        if all(file.exists() for file in outputs(step)):
            print(f"== {step}: done already, skipped")
        else:
            run(step)


if __name__ == "__main__":
    main()
