"""Searches a setup's settings with Optuna, e.g. python3 -m scripts.tune image_test --trials 20. The setup file needs a
TUNE(trial, setup) that returns the setup with the trial's values in it (see setups/image_test.py). Each trial is an
ordinary training run in results/<setup>/tuning/trial_<n>/, scored by the setup's select metric, and stopped early when
it falls behind the other trials at the same epoch. Running the same command again adds trials to the same study.
While it runs, the study is shown in the browser by optuna-dashboard; python3 -m scripts.tune image_test --dashboard
shows it without tuning."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse
import dataclasses
import importlib
import threading
from wsgiref.simple_server import WSGIRequestHandler, make_server

import optuna

from core.dataset.classes import CLASSES
from core.runs.report import better, formatted
from core.runs.run import class_suffix
from core.training.model import load_setup
from core.training.trainer import train


class QuietHandler(WSGIRequestHandler):
    # Leaves the terminal to training: the dashboard's requests are not logged.
    def log_message(self, *arguments):
        pass


def start_dashboard(storage, port):
    # Serves optuna-dashboard on the first free port from port on, in the background; returns that port.
    from optuna_dashboard import wsgi
    for candidate in range(port, port + 20):
        try:
            server = make_server("localhost", candidate, wsgi(storage), handler_class=QuietHandler)
        except OSError:
            continue
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return candidate
    raise SystemExit(f"no free port for the dashboard from {port} to {port + 19}; pass another with --port")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", help="a file name from setups/, without .py, whose file has a TUNE function")
    parser.add_argument("--trials", type=int, default=20, help="trials to run this time (default 20)")
    parser.add_argument("--classes", nargs="+", choices=list(CLASSES), help="tune on images of these classes only, instead of the setup's own choice")
    parser.add_argument("--all", action="store_true", help="tune on every image, even if the setup picks some classes")
    parser.add_argument("--dashboard", action="store_true", help="only show the study in the browser, without tuning")
    parser.add_argument("--port", type=int, default=8080, help="the dashboard's port, or the next free one after it (default 8080)")
    arguments = parser.parse_args()
    setup = load_setup(arguments.setup)
    tune = getattr(importlib.import_module(f"setups.{arguments.setup}"), "TUNE", None)
    if tune is None:
        raise SystemExit(f"setups/{arguments.setup}.py has no TUNE(trial, setup) to say what to search; see setups/image_test.py")
    if arguments.classes or arguments.all:
        setup = dataclasses.replace(setup, classes=None if arguments.all else tuple(arguments.classes))

    folder = setup.output / "tuning"
    storage = f"sqlite:///{folder / 'study.db'}"
    folder.mkdir(parents=True, exist_ok=True)
    study_name = arguments.setup + (f" {class_suffix(setup.classes)}" if setup.classes else "")
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=setup.seed),
        # No trial is stopped before 3 have finished, nor before its warmup is over.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=max(1, setup.warmup_epochs)),
    )

    # The study is made above if it did not exist, so the dashboard shows it from the start: refresh it to see new trials.
    port = start_dashboard(storage, arguments.port)
    print(f"dashboard of {folder}/study.db at http://localhost:{port}; refresh it to see new trials", flush=True)
    if arguments.dashboard:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            return

    def objective(trial):
        trial_setup = dataclasses.replace(tune(trial, setup), output=folder / f"trial_{trial.number}")
        print(f"\ntrial {trial.number}: " + ", ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}" for key, value in trial.params.items()), flush=True)

        def on_epoch(epoch, score):
            trial.report(score, epoch)
            if trial.should_prune():
                print(f"trial {trial.number} pruned at epoch {epoch}: behind the other trials", flush=True)
                raise optuna.TrialPruned()

        return train(trial_setup, arguments.setup, on_epoch)

    try:
        study.optimize(objective, n_trials=arguments.trials)
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to add more trials to the study.")
        raise SystemExit(130)

    finished = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not finished:
        print("no trial has finished yet")
        return
    select = f"{setup.select}"
    print(f"\n{len(study.trials)} trials in {folder}/study.db, {len(finished)} finished; best by val {select}:")
    for trial in sorted(finished, key=lambda trial: trial.value, reverse=True)[:5]:
        print(f"    trial {trial.number:<3} {select} {formatted(select, better(select, trial.value))} | " + ", ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}" for key, value in trial.params.items()))
    print(f"best model: {folder}/trial_{study.best_trial.number}/; put its values into a setup file to keep them")


if __name__ == "__main__":
    main()
