"""Speech -> image search with nothing trained: the audio CNN of speech_to_caption and the residual image CNN of image_resnet
meet in the caption space they were both trained into. python3 -m scripts.train speech_to_image only evaluates it."""

from pathlib import Path

from training.setup import Encoder, Setup

SETUP = Setup(
    output=Path("results/speech_to_image"),
    encoders={
        "audio": Encoder("audio_cnn", start=Path("results/speech_to_caption/model.pt"), frozen=True),
        "image": Encoder("image_resnet", start=Path("results/image_resnet/model.pt"), frozen=True),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[],
    evaluate=[("audio", "image"), ("text", "image"), ("audio", "text")],
    epochs=0,
)
