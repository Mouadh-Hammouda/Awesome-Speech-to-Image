"""Tunes a setup that has tune with Optuna. Each trial is an ordinary training run in results/<setup>/trial_<n>/, scored by
the setup's select metric, and stopped early when it falls behind the other trials at the same epoch. The study is kept in
results/<setup>/study.db, so running the same command again continues it up to its trials. While it runs, the study is
shown in the browser by optuna-dashboard."""

import dataclasses
import threading
from wsgiref.simple_server import WSGIRequestHandler, make_server

import optuna

from core.runs.report import better, formatted
from core.training.trainer import SEED, train


def pick(trial, key, space):
    # See Tune.space for what each form of space tries.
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


def described(params):
    return ", ".join(f"{key} {value:.3g}" if isinstance(value, float) else f"{key} {value}" for key, value in params.items())


def tune(setup, name, dashboard_only=False):
    space = setup.tune.space
    base = dataclasses.replace(setup, tune=None)  # each trial is a plain run
    # A misspelt key stops here, with the first value of its space, rather than inside the first trial.
    for key, values in space.items():
        base.with_value(key, values[0])

    folder = setup.output
    storage = f"sqlite:///{folder / 'study.db'}"
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        # No trial is stopped before 3 have finished, nor before its warmup is over.
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=max(1, setup.warmup_epochs)),
    )
    # Seeded by the trials so far, so a continued study picks new values instead of repeating the first run's.
    study.sampler = optuna.samplers.TPESampler(seed=SEED + len(study.trials))

    # The first trial runs tune.first; it is queued again if it was interrupted before any trial finished.
    queued = (optuna.trial.TrialState.WAITING, optuna.trial.TrialState.COMPLETE)
    if setup.tune.first and not any(trial.state in queued for trial in study.trials):
        study.enqueue_trial(setup.tune.first)

    # The study is made above if it did not exist, so the dashboard shows it from the start: refresh it to see new trials.
    port = start_dashboard(storage)
    print(f"dashboard of {folder}/study.db at http://localhost:{port}; refresh it to see new trials", flush=True)
    if dashboard_only:
        threading.Event().wait()

    def objective(trial):
        trial_setup = dataclasses.replace(base, output=folder / f"trial_{trial.number}")
        for key, values in space.items():
            trial_setup = trial_setup.with_value(key, pick(trial, key, values))
        print(f"\ntrial {trial.number}: {described(trial.params)}", flush=True)

        def on_epoch(epoch, score):
            trial.report(score, epoch)
            if trial.should_prune():
                print(f"trial {trial.number} pruned at epoch {epoch}: behind the other trials", flush=True)
                raise optuna.TrialPruned()

        return train(trial_setup, name, on_epoch)

    # Finished and pruned trials count towards the trials; one that was interrupted runs again.
    trials = setup.tune.trials
    done = sum(trial.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED) for trial in study.trials)
    if done < trials:
        print(f"{done} of {trials} trials done", flush=True)
    study.optimize(objective, n_trials=max(0, trials - done))

    finished = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not finished:
        print("no trial has finished yet")
        return
    select = f"{setup.select}"
    print(f"\n{len(study.trials)} trials in {folder}/study.db, {len(finished)} finished; best by val {select}:")
    for trial in sorted(finished, key=lambda trial: trial.value, reverse=True)[:5]:
        print(f"    trial {trial.number:<3} {select} {formatted(select, better(select, trial.value))} | {described(trial.params)}")
    print(f"best model: {folder}/trial_{study.best_trial.number}/; put its values into a setup file to keep them")
