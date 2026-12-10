"""speech_to_image, with the audio CNN fine-tuned on speech against the frozen image CNN, while still finding its own caption."""

from pathlib import Path

from data_processing.audio_data import augment_speech
from training.setup import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/speech_to_image_tuned"),
    encoders={
        "audio": Encoder("audio_cnn", start=Path("results/speech_to_caption/model.pt"), learning_rate=1e-4, augment=augment_speech, precision="bfloat16"),
        "image": Encoder("plain_cnn", start=Path("results/image_to_caption/model.pt"), frozen=True),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[Pair("audio", "image"), Pair("audio", "text", symmetric=False, cosine_weight=1.0)],
    evaluate=[("audio", "image"), ("audio", "text"), ("text", "image")],
    epochs=10,
    select="R@10",
    patience=3,
    batch="images",
    weight_decay=0.05,
    warmup_epochs=1,
)
