"""speech tuned, on every clip but with fewer epochs.
Scores are for comparing trials with each other; put the best values into setups/speech.py and train that with all its epochs.
"""

from dataclasses import replace
from pathlib import Path

from setups import Tune
from setups.speech import SETUP as SPEECH

SETUP = replace(
    SPEECH,
    output=Path("results/speech_tune"),
    epochs=15,
    patience=None,
    train_eval_images=None,  # only shows overfitting, and takes time every epoch
    # The format is explained in setups/__init__.py, at Tune. The network and the mel bands stay as they are:
    # only how it is trained is searched.
    tune=Tune(
        trials=20,
        space={
            "audio.learning_rate": (3e-4, 3e-3, "log"),
            "weight_decay": (1e-3, 0.3, "log"),
            "pairs.0.cosine_weight": [0.0, 0.5, 1.0, 2.0],  # 0 is contrastive only
            "batch_size": [128, 256],  # 512 long clips do not fit on a 4 GB GPU
        },
        # What setups/speech.py trained with before the search, as the score to beat.
        first={"audio.learning_rate": 1e-3, "weight_decay": 0.05, "pairs.0.cosine_weight": 1.0, "batch_size": 256},
    ),
)
