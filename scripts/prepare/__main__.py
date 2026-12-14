"""Prepares the data under data/: python3 -m scripts.prepare runs every step whose files are not there yet, in order;
python3 -m scripts.prepare <step> runs that one step even if its files exist."""

import argparse
import importlib

from core.dataset.layout import OUTPUTS

STEPS = list(OUTPUTS)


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
        if all(file.exists() for file in OUTPUTS[step]):
            print(f"== {step}: done already, skipped")
        else:
            run(step)


if __name__ == "__main__":
    main()
