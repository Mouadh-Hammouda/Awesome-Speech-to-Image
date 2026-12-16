"""Speech -> image search with nothing trained: the audio CNN of speech and the image CNN of image meet in the caption space."""

from pathlib import Path

from setups import Encoder, Setup

SETUP = Setup(
    output=Path("results/search"),
    encoders={
        "audio": Encoder("audio_cnn", start=Path("results/speech/model.pt"), frozen=True),
        "image": Encoder("image_resnet", start=Path("results/image/model.pt"), frozen=True),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[],
    evaluate=[("audio", "image"), ("text", "image"), ("audio", "text")],
    epochs=0,
)
