"""The plain image CNN, trained into the frozen BGE-M3 caption space."""

from pathlib import Path

from augmentations import augment_images
from setups import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/image_plain"),
    encoders={
        "image": Encoder("plain_cnn", learning_rate=2e-3, augment=augment_images),
        "text": Encoder("bge_m3", frozen=True),
    },
    pairs=[Pair("text", "image", symmetric=False)],
    evaluate=[("text", "image"), ("image", "text")],
    epochs=35,
    patience=5,
    batch="images, all rows",
    weight_decay=1.0,
    warmup_epochs=2,
    ema_decay=0.99,
    clip_norm=5.0,
)

# What python3 -m scripts.tune image_plain searches, starting from SETUP above: "trials" is how many trials in all, so
# running the command again continues up to it. For a setting, [a, b, c] tries one of these values,
# (low, high) any number in between, and (low, high, "log") the same spread evenly over the powers of ten.
# "image.learning_rate" is a field of the image Encoder; "image.dropout", which is not one, an option of its model.
TUNE = {
    "trials": 30,
    "image.learning_rate": (1e-4, 1e-2, "log"),
    "weight_decay": (1e-3, 3.0, "log"),
    "ema_decay": [0.9, 0.99, 0.999],
    "image.channels": [(32, 64, 128), (32, 64, 256, 512), (64, 128, 256, 512)],
    "image.convs_per_block": (1, 3),
    "image.head": [256, 512, 1024],
    "image.dropout": (0.0, 0.5),
}
