"""Every run under results/ in one table: its setup, encoders, and best val result (read back through training.run.Results)."""

import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/compare_runs.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.run import RESULTS_DIR, Results, runs


def read_runs():
    # Every run with a run_config.json; a run still in its first epoch has no best result yet.
    return [Results(folder) for folder in runs("run_config.json")]


def encoders(config):
    # e.g. "image plain_cnn, text bge_m3 (frozen)"
    return ", ".join(f"{modality} {spec['architecture']}" + (" (frozen)" if spec["frozen"] else "") for modality, spec in config["encoders"].items())


def scores(best):
    # The best epoch and the result of the search that selected it.
    if best is None:
        return "    -  (no epoch yet)"
    metrics = best.metrics
    return f"{best.epoch:>5}  {best.search} R@1/5/10 {metrics['R@1']:.1f}/{metrics['R@5']:.1f}/{metrics['R@10']:.1f}, median rank {metrics['median rank']:.0f}"


def row(run, name):
    config = run.config()
    return f"{name:34} {config['setup']:22} {encoders(config):58} {scores(run.best())}"


def main():
    found = read_runs()
    if not found:
        raise SystemExit(f"No run_config.json found under {RESULTS_DIR}")
    print(f"{'run':34} {'setup':22} {'encoders':58} {'epoch':>5}  best val (first search)")
    for run in found:
        print(row(run, str(run.folder.relative_to(RESULTS_DIR))))


if __name__ == "__main__":
    main()
