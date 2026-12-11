"""Writes evaluation.csv of an already trained setup from its saved best model, without training, e.g.
python3 -m scripts.evaluate speech_to_caption, or the run on some classes only: python3 -m scripts.evaluate image_to_caption --classes CAT DOG"""

import argparse

from core.dataset.classes import CLASSES
from core.runs.run import Run
from core.training.model import load_setup
from core.runs.report import print_table
from core.training.trainer import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", nargs="+", help="file names from setups/, without .py")
    parser.add_argument("--classes", nargs="+", choices=list(CLASSES), help="the run on images of these classes only")
    arguments = parser.parse_args()
    for name in arguments.setup:
        setup = load_setup(name)
        run = Run(setup, name, tuple(arguments.classes) if arguments.classes else setup.classes)
        model = run.load()
        results = evaluate_run(model, model.split("val"), model.split("train"))
        print(name)
        print_table(results)
        print(f"wrote {run.write_evaluation(results)}\n")


if __name__ == "__main__":
    main()
