"""Trains one setup from setups/, e.g. python3 -m scripts.train speech. A setup with tune, like image_tune, is tuned
instead: Optuna runs its trials, each an ordinary training run, and shows the study in the browser while it runs.
python3 -m scripts.train <setup> --dashboard shows a tuning setup's study without tuning."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse

from core.training.model import load_setup
from core.training.trainer import train
from core.training.tuning import tune
from core.runs.naming import named_setup


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", help="a file name from setups/, without .py")
    parser.add_argument("--dashboard", action="store_true", help="for a tuning setup: only show its study in the browser")
    parser.add_argument("--name", help="save this run in <setup output>/<setup>_<name>")
    arguments = parser.parse_args()
    setup = load_setup(arguments.setup)
    try:
        setup = named_setup(setup, arguments.setup, arguments.name)
    except ValueError as error:
        parser.error(str(error))
    if arguments.dashboard and setup.tune is None:
        raise SystemExit(f"setups/{arguments.setup}.py has no tune, so there is no study to show")
    try:
        if setup.tune is None:
            train(setup, arguments.setup)
        else:
            tune(setup, arguments.setup, dashboard_only=arguments.dashboard)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue.")
        raise SystemExit(130)


if __name__ == "__main__":
    main()
