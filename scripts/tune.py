"""Searches a setup's settings with Optuna, e.g. python3 -m scripts.tune image_plain. The setup file needs TUNE, a dict of
how many trials the study runs in all and of the settings to search and what to try for each (see setups/image_plain.py). Each trial is an
ordinary training run in results/<setup>/tuning/trial_<n>/, scored by the setup's select metric, and stopped early when
it falls behind the other trials at the same epoch. Running the same command again continues the study up to its trials.
While it runs, the study is shown in the browser by optuna-dashboard; python3 -m scripts.tune <setup> --dashboard
shows it without tuning."""

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse
import dataclasses
import importlib
import threading
from wsgiref.simple_server import WSGIRequestHandler, make_server

import optuna

from core.runs.report import better, formatted
from core.training.model import load_setup
from core.training.trainer import SEED, train


def pick(trial, key, space):
    # [a, b, c] tries one of these values; (low, high) any number in between, ints if both are ints; (low, high, "log")
    # the same, spread evenly over the powers of ten, for settings like learning rates.
    if isinstance(space, list):
        if all(value is None or isinstance(value, (bool, int, float, str)) for value in space):
            return trial.suggest_categorical(key, space)
        # Optuna stores only plain values, so a choice like a tuple of channels is picked by its text.
        names = [str(value) for value in space]
        return space[names.index(trial.suggest_categorical(key, names))]
    low, high, *scale = space
    log = scale == ["log"]
    if isinstance(low, int) and isinstance(high, int):
        return trial.suggest_int(key, low, high, log=log)
    return trial.suggest_float(key, low, high, log=log)


class QuietHandler(WSGIRequestHandler):
    # Leaves the terminal to training: the dashboard's requests are not logged.
    def log_message(self, *arguments):
        pass


def start_dashboard(storage):
    # Serves optuna-dashboard in the background on a free port the system picks; returns that port.
    from optuna_dashboard import wsgi
    server = make_server("localhost", 0, wsgi(storage), handler_class=QuietHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_port


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setup", help="a file name from setups/, without .py, whose file has TUNE")
    parser.add_argument("--dashboard", action="store_true", help="only show the study in the browser, without tuning")
    arguments = parser.parse_args()
    setup = load_setup(arguments.setup)
    module = importlib.import_module(f"setups.{arguments.setup}")
    tune = dict(getattr(module, "TUNE", None) or {})
    trials = tune.pop("trials", None)
    if not tune or trials is None:
        raise SystemExit(f"setups/{arguments.setup}.py needs TUNE, a dict of how many trials to run and the settings to search, e.g. TUNE = {{\"trials\": 30, \"weight_decay\": (1e-3, 3.0, \"log\")}}")
    # A misspelt key stops here, with the first value of its space, rather than inside the first trial.
    for key, space in tune.items():
        setup.with_value(key, space[0])

    folder = setup.output / "tuning"
    storage = f"sqlite:///{folder / 'study.db'}"
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=arguments.setup,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # No trial is stopped before 3 have finished, nor before its warmup is over.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=max(1, setup.warmup_epochs)),
    )

    # The study is made above if it did not exist, so the dashboard shows it from the start: refresh it to see new trials.
    port = start_dashboard(storage)
    print(f"dashboard of {folder}/study.db at http://localhost:{port}; refresh it to see new trials", flush=True)
    if arguments.dashboard:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            return

    def objective(trial):
        trial_setup = dataclasses.replace(setup, output=folder / f"trial_{trial.number}")
        for key, space in tune.items():
            trial_setup = trial_setup.with_value(key, pick(trial, key, space))
        print(f"\ntrial {trial.number}: " + ", ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}" for key, value in trial.params.items()), flush=True)

        def on_epoch(epoch, score):
            trial.report(score, epoch)
            if trial.should_prune():
                print(f"trial {trial.number} pruned at epoch {epoch}: behind the other trials", flush=True)
                raise optuna.TrialPruned()

        return train(trial_setup, arguments.setup, on_epoch)

    # Finished and pruned trials count towards the trials; one that was interrupted runs again.
    done = sum(trial.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for trial in study.trials)
    if done < trials:
        print(f"{done} of {trials} trials done", flush=True)
    try:
        study.optimize(objective, n_trials=max(0, trials - done))
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue the study.")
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
