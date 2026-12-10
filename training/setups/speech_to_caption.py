"""The audio CNN, trained from spoken captions into the frozen BGE-M3 caption space; it never sees an image
(val speech->own caption R@1 83.7 at epoch 37)."""

from pathlib import Path

from data_processing.audio_data import augment_speech
from training.setup import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/speech_to_caption"),
    encoders={
        "audio": Encoder("audio_cnn", learning_rate=1e-3, augment=augment_speech, precision="bfloat16"),
        "text": Encoder("bge_m3", frozen=True),
    },
    # Each clip has to pick its own caption among the batch's, and come close to it.
    pairs=[Pair("audio", "text", symmetric=False, cosine_weight=1.0)],
    evaluate=[("audio", "text")],
    epochs=40,
    patience=5,
    batch="rows",
    weight_decay=0.05,
    warmup_epochs=2,
)
