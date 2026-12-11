"""The residual image CNN, trained from scratch into the frozen BGE-M3 caption space like image_to_caption, on a long schedule:
the plain CNN was still improving when its learning rate reached zero. About 4 min per epoch on an M1, so 80 epochs take 5-6 h."""

import dataclasses
from pathlib import Path

from setups.image_to_caption import SETUP as IMAGE_TO_CAPTION

SETUP = dataclasses.replace(
    IMAGE_TO_CAPTION,
    output=Path("results/image_resnet"),
    encoders={**IMAGE_TO_CAPTION.encoders, "image": dataclasses.replace(IMAGE_TO_CAPTION.encoders["image"], architecture="image_resnet")},
    epochs=80,
    # Generous, so a flat stretch early in the long cosine schedule does not end the run.
    patience=10,
)
