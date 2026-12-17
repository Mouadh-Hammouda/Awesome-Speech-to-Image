"""image tuned, on a quicker copy: the 7 object classes only (about a fifth of the images) and fewer epochs.
Scores are for comparing trials with each other; put the best values into setups/image.py and train that on every image.
"""

from dataclasses import replace
from pathlib import Path

from setups import Tune
from setups.image import SETUP as IMAGE

SETUP = replace(
    IMAGE,
    output=Path("results/image_tune"),
    # PEOPLE is left out: it alone has over twice as many images as the other classes together.
    classes=("CAT", "DOG", "PIZZA", "CAR", "BUILDING", "PLANE", "COMPUTER"),
    epochs=6,
    patience=3,
    # The format is explained in setups/__init__.py, at Tune. Only what carries over to the full run is searched:
    # ema_decay is left out because it averages over steps, and a tuning epoch has a fifth of the full run's steps (85 to 429),
    # so the best value here is not the best there; dropout because weight_decay already searches how much to regularise.
    tune=Tune(
        trials=30,
        space={
            "image.learning_rate": (3e-4, 1e-2, "log"),
            "weight_decay": (1e-3, 3.0, "log"),
            "pairs.0.cosine_weight": [
                0.0,
                0.5,
                1.0,
                2.0,
            ],  # 0 is contrastive only; Mouadh's loss is the cosine alone
            # The network's size; a fifth of the data favours smaller ones, so do not take a small win here as final.
            "image.channels": [
                (32, 64, 128),
                (64, 128, 256),
                (32, 64, 128, 256),
                (64, 128, 256, 512),
            ],
            "image.convs_per_block": (1, 2),
        },
    ),
)
