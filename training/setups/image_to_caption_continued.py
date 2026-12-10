"""image_to_caption continued from the best model (epoch 14, val text->image R@1 5.8) of a 35-epoch MPS run that diverged at epoch 15:
a fresh 20-epoch schedule at half the peak learning rate, with gradient clipping. Saves where image_to_caption does, so speech_to_image picks it up."""

import dataclasses
from pathlib import Path

from training.setup import Pair
from training.setups.image_to_caption import SETUP as FRESH

START = Path("results/archive/image_to_caption_35ep_diverged_e15/model.pt")

SETUP = dataclasses.replace(
    FRESH,
    encoders={**FRESH.encoders, "image": dataclasses.replace(FRESH.encoders["image"], start=START, learning_rate=1e-3)},
    # Starts at the temperature the diverged run had learned by epoch 14.
    pairs=[Pair("text", "image", symmetric=False, temperature=0.042)],
    epochs=20,
    warmup_epochs=1,
    clip_norm=5.0,
)
