import argparse
import sys
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna

from common import TEMPERATURE, TRAIN_CLASSES, create_run_directory
from training.train_image_to_caption import SEED, main as train

BLOCK_COUNTS = [7, 6, 5, 4]
TEMPERATURES = [0.02, 0.03, TEMPERATURE, 0.08, 0.12]
DROPOUTS = [0.0, 0.10, 0.20]
DROPOUT_SEEDS = [SEED, 54, 55]


def report_dropout(trials):
    scores = {(trial.params["seed"], trial.params["dropout"]): trial.value for trial in trials}
    print("Peak validation Recall@10 and change from 0% dropout within each seed")
    for seed in DROPOUT_SEEDS:
        baseline = scores[seed, 0.0]
        for dropout in DROPOUTS:
            score = scores[seed, dropout]
            print(f"seed={seed}  dropout={dropout:.0%}  {score:.2f}%  ({score - baseline:+.2f} pp)")

    averages = {dropout: mean(scores[seed, dropout] for seed in DROPOUT_SEEDS) for dropout in DROPOUTS}
    print("Mean peak validation Recall@10 across all study seeds")
    for dropout, score in averages.items():
        print(f"dropout={dropout:.0%}  {score:.2f}%  ({score - averages[0.0]:+.2f} pp)")


def main(experiment="depth"):
    if experiment == "temperature":
        parameter, choices, reference = "temperature", TEMPERATURES, TEMPERATURE
    elif experiment == "dropout":
        parameter, choices, reference = "dropout", DROPOUTS, 0.0
    else:
        parameter, choices, reference = "num_blocks", BLOCK_COUNTS, 7

    grid = {parameter: choices}
    if experiment == "dropout":
        grid["seed"] = DROPOUT_SEEDS
    sampler = optuna.samplers.GridSampler(grid, seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        value = trial.suggest_categorical(parameter, choices)
        run_directory = create_run_directory(TRAIN_CLASSES)
        trial.set_user_attr("run_directory", str(run_directory))
        if experiment == "temperature":
            return train(num_blocks=6, temperature=value, run_directory=run_directory)
        if experiment == "dropout":
            seed = trial.suggest_categorical("seed", DROPOUT_SEEDS)
            return train(num_blocks=6, temperature=0.05, dropout=value, seed=seed, run_directory=run_directory)
        return train(num_blocks=value, run_directory=run_directory)

    study.optimize(objective)

    if experiment == "dropout":
        report_dropout(study.trials)
        return

    scores = {trial.params[parameter]: trial.value for trial in study.trials}
    reference_score = scores[reference]
    print(f"Peak validation Recall@10 compared with {parameter}={reference} ({reference_score:.2f}%)")
    for value in choices:
        difference = scores[value] - reference_score
        print(f"{parameter}={value}  {scores[value]:.2f}%  ({difference:+.2f} pp)")
    print(f"Best {parameter}={study.best_params[parameter]}  {study.best_value:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a fresh CNN for each setting in the selected study.")
    parser.add_argument("--study", choices=("depth", "temperature", "dropout"), default="depth")
    main(parser.parse_args().study)
