"""The pieces a training setup in setups/ is plugged together from."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from runs.metrics import find

BATCHES = ("images", "images, all rows", "rows")


@dataclass
class Encoder:
    # A name from models.ARCHITECTURES.
    architecture: str
    # A model.pt to load this encoder's weights from: one that holds "<modality>_encoder", or one saved by the earlier
    # one-script-per-model training, which holds a single encoder as "model". None starts from random weights.
    start: Path | None = None
    # A frozen encoder is never trained; it can still be in pairs and evaluation.
    frozen: bool = False
    learning_rate: float = 1e-3
    # Applied to a training batch on the device, e.g. random crops. Images without one are only resized.
    augment: Callable | None = None
    # Mixed precision on CUDA, "float16" or "bfloat16"; None, and any other device, trains in float32.
    precision: str | None = None


@dataclass
class Pair:
    # Two modalities trained towards each other with a contrastive loss; the losses of all pairs are added.
    # Each first input's positive is the second input of the same row when both come one per row (a recording and the
    # caption it is a reading of), else of the same image. Other rows of the same image are left out of its loss.
    first: str
    second: str
    # Also trains second -> first and averages the two directions, as CLIP does; otherwise only first finds second.
    symmetric: bool = True
    # Adds this weight times the mean cosine distance between each first input and its positive.
    cosine_weight: float = 0.0
    # The starting temperature, learned unless learn_temperature is False.
    temperature: float = 0.07
    learn_temperature: bool = True


@dataclass
class Setup:
    # Where model.pt and checkpoint.pt go; a run on only some classes gets a subfolder, e.g. cat_dog/.
    output: Path
    # One encoder per modality, keyed "audio", "image", or "text". The key is also its name in the saved files.
    encoders: dict[str, Encoder]
    # No pairs trains nothing: python3 -m scripts.train <setup> then only evaluates the encoders as they start.
    pairs: list[Pair]
    # (query, target) searches reported every epoch; the first one picks the best model.
    evaluate: list[tuple[str, str]]
    epochs: int
    # The metric of the first evaluated search that picks the best model: any in runs.metrics.METRICS, overall ("R@1")
    # or over one class's queries ("CAT R@1"). Recall counts a query's own target: the exact row when both are rows,
    # else its image (any caption of the image, from an image query).
    select: str = "R@1"
    # Stops after this many epochs without a new best model; None always runs every epoch.
    patience: int | None = None
    # "images": a batch of images, each with one random row (a recording and its caption).
    # "images, all rows": a batch of images, each with all its rows. "rows": a batch of rows, each with its image.
    batch: str = "images"
    batch_size: int = 256
    # AdamW, with weight decay on the weight matrices only.
    weight_decay: float = 0.0
    # Steps of linear warmup from zero, then a cosine curve down to zero, stepped once per batch.
    warmup_epochs: int = 0
    # Keeps an exponential moving average of the trained weights, which is what is evaluated and saved.
    ema_decay: float | None = None
    # Scales the gradients down to at most this total norm before each step; None leaves them as they are.
    clip_norm: float | None = None
    # Also evaluated every epoch on this many train images (and their rows), to show overfitting; None skips it.
    train_eval_images: int | None = 2000
    # Names from dataset.classes.CLASSES to train and validate on, e.g. ("CAT", "DOG"); None uses every image.
    classes: tuple[str, ...] | None = None
    seed: int = 53

    def __post_init__(self):
        for pair in self.pairs:
            assert pair.first in self.encoders and pair.second in self.encoders, f"pair {pair.first}-{pair.second} uses an encoder the setup does not have"
        for query, target in self.evaluate:
            assert query in self.encoders and target in self.encoders, f"search {query}->{target} uses an encoder the setup does not have"
        assert self.evaluate, "a setup needs at least one search to evaluate"
        assert find(self.select), f"unknown selection {self.select}"
        assert find(self.select).per_epoch, f"{self.select} is not computed every epoch, so it cannot pick the best model"
        assert self.batch in BATCHES, f"unknown batch {self.batch}"
