"""The audio CNN, trained from spoken captions into the frozen BGE-M3 caption space; it never sees an image."""

from pathlib import Path

from augmentations import augment_speech
from setups import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/speech"),
    encoders={
        "audio": Encoder("audio_cnn", learning_rate=1e-3, augment=augment_speech),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[Pair("audio", "text", symmetric=False, cosine_weight=1.0)],
    evaluate=[("audio", "text")],
    epochs=40,
    patience=5,
    batch="rows",
    weight_decay=0.05,
    warmup_epochs=2,
)
