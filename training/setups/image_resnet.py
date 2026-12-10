"""The residual image CNN, trained into the frozen BGE-M3 caption space the same way as image_to_caption."""

import dataclasses
from pathlib import Path

from training.setup import Encoder
from training.setups.image_to_caption import SETUP as IMAGE_TO_CAPTION

SETUP = dataclasses.replace(
    IMAGE_TO_CAPTION,
    output=Path("results/image_resnet"),
    encoders={**IMAGE_TO_CAPTION.encoders, "image": dataclasses.replace(IMAGE_TO_CAPTION.encoders["image"], architecture="image_resnet")},
)
