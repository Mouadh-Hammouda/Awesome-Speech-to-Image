"""Writes evaluation.csv of an already trained setup from its saved best model, without training, e.g.
python3 -m scripts.evaluate speech"""

import argparse

from core.runs.run import Run
from core.training.model import load_setup
from core.runs.report import print_table
from core.training.trainer import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", nargs="+", help="file names from setups/, without .py")
    arguments = parser.parse_args()
    for name in arguments.setup:
        setup = load_setup(name)
        run = Run(setup, name)
        model = run.load()
        results = evaluate_run(model, run.split("val"), run.split("train"))
        print(name)
        print_table(results)
        print(f"wrote {run.write_evaluation(results)}\n")


if __name__ == "__main__":
    main()
