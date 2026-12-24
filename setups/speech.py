"""The audio CNN, trained from spoken captions into the frozen BGE-M3 caption space; it never sees an image."""

from pathlib import Path

from augmentations import augment_speech
from setups import Encoder, Pair, Setup

# learning_rate, weight_decay and cosine_weight are those of the best Optuna trial (speech_tune, trial 14).
SETUP = Setup(
    output=Path("results/speech"),
    encoders={
        "audio": Encoder("audio_cnn", learning_rate=0.00295, augment=augment_speech),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[Pair("audio", "text", symmetric=True, cosine_weight=0.5)],
    evaluate=[("audio", "text")],
    epochs=60,
    patience=5,
    batch="rows",
    weight_decay=0.00352,
    warmup_epochs=2,
)
