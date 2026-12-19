import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import optuna

from common import TRAIN_CLASSES, create_run_directory
from training.train_image_to_caption import SEED, main as train, save_csv

BLOCK_COUNTS = [6, 5, 4]


def summarize_run(run_directory, num_blocks):
    config = json.loads((run_directory / "run_config.json").read_text())
    with (run_directory / "metric_history.csv").open() as file:
        rows = list(csv.DictReader(file))
    best = max(rows, key=lambda row: float(row["val_recall_at_10"]))
    return dict(
        num_blocks=num_blocks,
        trainable_parameters=config["trainable_parameters"],
        best_epoch=int(best["epoch"]),
        val_recall_at_1=float(best["val_recall_at_1"]),
        val_recall_at_5=float(best["val_recall_at_5"]),
        val_recall_at_10=float(best["val_recall_at_10"]),
        mean_train_seconds=sum(float(row["train_seconds"]) for row in rows) / len(rows),
        total_epoch_seconds=float(rows[-1]["cumulative_measured_seconds"]),
        run_directory=str(run_directory),
    )


def main(baseline_dir):
    sampler = optuna.samplers.GridSampler({"num_blocks": BLOCK_COUNTS}, seed=SEED)
    study = optuna.create_study(
        study_name="cnn_depth",
        storage=f"sqlite:///{baseline_dir / 'cnn_depth.db'}",
        direction="maximize",
        sampler=sampler,
        load_if_exists=True,
    )

    def objective(trial):
        num_blocks = trial.suggest_categorical("num_blocks", BLOCK_COUNTS)
        run_directory = create_run_directory(TRAIN_CLASSES)
        trial.set_user_attr("run_directory", str(run_directory))
        return train(num_blocks=num_blocks, run_directory=run_directory)

    def save_comparison(study, trial=None):
        rows = [summarize_run(baseline_dir, 7)]
        for result in study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
            rows.append(summarize_run(Path(result.user_attrs["run_directory"]), result.params["num_blocks"]))
        rows.sort(key=lambda row: row["num_blocks"], reverse=True)
        save_csv(baseline_dir / "depth_comparison.csv", rows, rows[0])

    save_comparison(study)
    if not sampler.is_exhausted(study):
        study.optimize(objective, callbacks=[save_comparison])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare CNN depth using the existing seven-block baseline.")
    parser.add_argument("baseline_dir", type=Path)
    main(parser.parse_args().baseline_dir)
