"""Training curves of runs from their training_metrics.csv: python3 tools/plot_training.py [setup or results folder ...].
With none, every run under results/; with several, also one comparison plot."""

import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/plot_training.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.plots import plot_run, plot_runs
from training.run import RESULTS_DIR, Results, runs


def run_folders(names):
    # A name is a setup (results/<name>) or a folder; none means every folder with a training_metrics.csv.
    if not names:
        return runs("training_metrics.csv")
    return [Path(name) if Path(name).is_dir() else RESULTS_DIR / name for name in names]


def main():
    folders = run_folders(sys.argv[1:])
    if not folders:
        raise SystemExit(f"No training_metrics.csv found under {RESULTS_DIR}")
    found = [Results(folder) for folder in folders]
    for run in found:
        print(f"wrote {plot_run(run)}")
    if len(found) > 1:
        output_file = RESULTS_DIR / "training_comparison.png"
        plot_runs(found, output_file)
        print(f"wrote {output_file}")


if __name__ == "__main__":
    main()
