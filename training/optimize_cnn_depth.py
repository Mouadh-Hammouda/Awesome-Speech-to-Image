import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna

from common import TEMPERATURE, TRAIN_CLASSES, create_run_directory
from training.train_image_to_caption import SEED, main as train

BLOCK_COUNTS = [7, 6, 5, 4]
TEMPERATURES = [0.02, 0.03, TEMPERATURE, 0.08, 0.12]
DROPOUTS = [0.10]
# Six-block, temperature 0.05, seed 53, epoch 21 of the 2026-12-30 study.
NO_DROPOUT_RECALL = 38.66


def main(experiment="depth"):
    if experiment == "temperature":
        parameter, choices, reference = "temperature", TEMPERATURES, TEMPERATURE
    elif experiment == "dropout":
        parameter, choices, reference = "dropout", DROPOUTS, 0.0
    else:
        parameter, choices, reference = "num_blocks", BLOCK_COUNTS, 7

    sampler = optuna.samplers.GridSampler({parameter: choices}, seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial):
        value = trial.suggest_categorical(parameter, choices)
        run_directory = create_run_directory(TRAIN_CLASSES)
        trial.set_user_attr("run_directory", str(run_directory))
        if experiment == "temperature":
            return train(num_blocks=6, temperature=value, run_directory=run_directory)
        if experiment == "dropout":
            return train(num_blocks=6, temperature=0.05, dropout=value, run_directory=run_directory)
        return train(num_blocks=value, run_directory=run_directory)

    study.optimize(objective, n_trials=len(choices))

    scores = {trial.params[parameter]: trial.value for trial in study.trials}
    reference_score = NO_DROPOUT_RECALL if experiment == "dropout" else scores[reference]
    print(f"Peak validation Recall@10 compared with {parameter}={reference} ({reference_score:.2f}%)")
    for value in choices:
        difference = scores[value] - reference_score
        print(f"{parameter}={value}  {scores[value]:.2f}%  ({difference:+.2f} pp)")
    if experiment != "dropout":
        print(f"Best {parameter}={study.best_params[parameter]}  {study.best_value:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a fresh CNN for each setting in the selected study.")
    parser.add_argument("--study", choices=("depth", "temperature", "dropout"), default="depth")
    main(parser.parse_args().study)
