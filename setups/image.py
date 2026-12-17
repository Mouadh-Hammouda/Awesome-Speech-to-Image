"""Mouadh's image CNN, trained into the frozen BGE-M3 caption space with every caption as its own pair."""

from pathlib import Path

from augmentations import augment_images
from setups import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/image"),
    encoders={
        "image": Encoder("image_cnn", learning_rate=2e-3, augment=augment_images),
        "text": Encoder("bge_m3", frozen=True),
    },
    # Contrastive, plus Mouadh's 1 - cosine to the own caption.
    pairs=[Pair("text", "image", symmetric=False, cosine_weight=1.0)],
    evaluate=[("text", "image"), ("image", "text")],
    # "rows" sees every image about 5 times an epoch, once per caption, so fewer epochs than an image-batched setup.
    epochs=20,
    patience=4,
    batch="rows",
    weight_decay=1.0,
    warmup_epochs=1,
    ema_decay=0.99,
    clip_norm=5.0,
)

