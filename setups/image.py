"""The residual image CNN, trained into the frozen BGE-M3 caption space on a long schedule."""

from pathlib import Path

from augmentations import augment_images
from setups import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/image"),
    encoders={
        "image": Encoder("image_resnet", learning_rate=2e-3, augment=augment_images),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[Pair("text", "image", symmetric=False)],
    evaluate=[("text", "image"), ("image", "text")],
    epochs=80,
    patience=10,
    batch="images, all rows",
    weight_decay=1.0,
    warmup_epochs=2,
    ema_decay=0.99,
    clip_norm=5.0,
)
