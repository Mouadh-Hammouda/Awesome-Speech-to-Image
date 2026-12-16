"""Trains one setup from setups/, e.g. python3 -m scripts.train speech."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse

from core.training.model import load_setup
from core.training.trainer import train


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", help="a file name from setups/, without .py")
    arguments = parser.parse_args()
    setup = load_setup(arguments.setup)
    try:
        train(setup, arguments.setup)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue from the last saved epoch.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
