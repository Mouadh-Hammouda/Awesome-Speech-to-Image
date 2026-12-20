"""Writes evaluation.csv of an already trained setup from its saved best model, without training, e.g.
python3 -m scripts.evaluate speech"""

import argparse

from core.runs.run import Run
from core.runs.naming import named_setup
from core.training.model import load_setup
from core.training.trainer import evaluate_run


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", nargs="+", help="file names from setups/, without .py")
    parser.add_argument("--name", help="evaluate a named run (requires one setup)")
    arguments = parser.parse_args()
    if arguments.name is not None and len(arguments.setup) != 1:
        parser.error("--name requires exactly one setup")
    for name in arguments.setup:
        setup = load_setup(name)
        try:
            setup = named_setup(setup, name, arguments.name)
        except ValueError as error:
            parser.error(str(error))
        run = Run(setup, name)
        model = run.load()
        results = evaluate_run(model, run.split("val"), run.split("train"))
        print(f"wrote {run.write_evaluation(results)}")


if __name__ == "__main__":
    main()
