"""The plain image CNN, trained into the frozen BGE-M3 caption space (his 80-epoch run: val text->image R@1 15.7 at epoch 74; 35 epochs here to fit an M1)."""

from pathlib import Path

from data_processing.augment import augment
from training.setup import Encoder, Pair, Setup

SETUP = Setup(
    output=Path("results/image_to_caption"),
    encoders={
        "image": Encoder("plain_cnn", learning_rate=2e-3, augment=augment, precision="float16"),
        "text": Encoder("bge_m3", frozen=True),
    },
    # Each caption has to pick its own image out of the batch's images.
    pairs=[Pair("text", "image", symmetric=False)],
    evaluate=[("text", "image"), ("image", "text")],
    epochs=35,
    patience=5,
    batch="images, all rows",
    weight_decay=1.0,
    warmup_epochs=2,
    ema_decay=0.99,
    # Without it a run on MPS (fp32, no GradScaler to skip overflowing steps) diverged at epoch 15; typical norms are about 2.
    clip_norm=5.0,
)
