"""Every run under results/ in one table: its setup, encoders, and best val result (read back through runs.run.Results)."""

from runs.metrics import describe
from runs.run import RESULTS_DIR, Results, runs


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
    return f"{best.epoch:>5}  {best.search} {describe(best.metrics)}"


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
