"""image_to_caption on a short schedule and two classes, into its own folder: a quick check that training, evaluation,
logging and plots all work, without touching results/image_to_caption."""

import dataclasses
from pathlib import Path

from setups.image_to_caption import SETUP as IMAGE_TO_CAPTION

SETUP = dataclasses.replace(
    IMAGE_TO_CAPTION,
    output=Path("results/image_test"),
    epochs=10,
    patience=None,
    warmup_epochs=1,
    classes=("CAT", "DOG"),
    # Two classes leave val 126 images: a batch has to be smaller than that for the val loss to have a full batch.
    batch_size=32,
)


def TUNE(trial, setup):
    # What python3 -m scripts.tune image_test searches: the setup with this trial's values in it.
    # The CNN's shape: its blocks' channels start at first_channels and double each block, up to 512.
    blocks = trial.suggest_int("blocks", 3, 5)
    first_channels = trial.suggest_categorical("first_channels", [16, 32, 64])
    options = {
        "channels": tuple(min(first_channels * 2**block, 512) for block in range(blocks)),
        "convs_per_block": trial.suggest_int("convs_per_block", 1, 3),
        "head": trial.suggest_categorical("head", [256, 512, 1024]),
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
    }
    image = dataclasses.replace(setup.encoders["image"], options=options, learning_rate=trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True))
    return dataclasses.replace(
        setup,
        encoders={**setup.encoders, "image": image},
        weight_decay=trial.suggest_float("weight_decay", 1e-3, 3.0, log=True),
        ema_decay=trial.suggest_categorical("ema_decay", [0.9, 0.99, 0.999]),
    )
