"""Trains one setup from setups/, e.g. python3 -m scripts.train speech_to_caption, or on some classes only:
python3 -m scripts.train image_to_caption --classes CAT DOG"""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse
import dataclasses

from core.dataset.classes import CLASSES
from core.training.model import load_setup
from core.training.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", help="a file name from setups/, without .py")
    parser.add_argument("--classes", nargs="+", choices=list(CLASSES), help="train on images of these classes only, instead of the setup's own choice")
    parser.add_argument("--all", action="store_true", help="train on every image, even if the setup picks some classes")
    arguments = parser.parse_args()
    setup = load_setup(arguments.setup)
    if arguments.classes or arguments.all:
        setup = dataclasses.replace(setup, classes=None if arguments.all else tuple(arguments.classes))
    try:
        train(setup, arguments.setup)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue from the last saved epoch.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
