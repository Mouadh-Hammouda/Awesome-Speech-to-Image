"""One setup per file; python3 -m scripts.train <file name> trains it, or tunes it if it has tune. To try something new, copy a file and change it."""

import inspect
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from metrics import METRICS
from models import ARCHITECTURES
from core.runs.report import metric, split_key

# "images": each image with one random row. "images, all rows": each image with all its rows. "rows": each row with its image.
BATCHES = ("images", "images, all rows", "rows")


@dataclass
class Encoder:
    architecture: str  # a name from models.ARCHITECTURES
    start: Path | None = None  # a model.pt to load weights from; None is random weights
    frozen: bool = False  # never trained, but can still be paired and evaluated
    learning_rate: float = 1e-3
    augment: Callable | None = None  # a function from augmentations.py, applied to training batches
    options: dict = field(default_factory=dict)  # arguments for the architecture's class


@dataclass
class Pair:
    # Two modalities trained towards each other with a contrastive loss.
    first: str
    second: str
    symmetric: bool = True  # also train second -> first, as CLIP does
    cosine_weight: float = 0.0  # adds this weight times the cosine distance to the positive
    temperature: float = 0.07  # starting value; it is learned


@dataclass
class Tune:
    # Makes a setup a tuning setup: Optuna runs trials of it, each an ordinary training run with values picked from space.
    trials: int  # in all, so running the same command again continues up to it
    # Setting name -> what to try. [a, b, c] tries one of these values; (low, high) any number in between, ints if both
    # are ints; (low, high, "log") the same, spread evenly over the powers of ten. Names as in Setup.with_value.
    space: dict
    # Values for the first trial, one for every name in space; None lets Optuna pick them like any other.
    first: dict | None = None


@dataclass
class Setup:
    output: Path  # where model.pt and checkpoint.pt go
    encoders: dict[str, Encoder]  # keyed "audio", "image" or "text"
    pairs: list[Pair]  # empty trains nothing and only evaluates
    evaluate: list[tuple[str, str]]  # (query, target) searches; the first picks the best model
    epochs: int
    select: str = "MRR"  # metric that picks the best model, from metrics.METRICS, e.g. "MRR" or "CAT R@1"
    patience: int | None = None  # stop after this many epochs without a new best; None runs every epoch
    batch: str = "images"  # one of BATCHES
    batch_size: int = 256
    weight_decay: float = 0.0  # AdamW, on weight matrices only
    warmup_epochs: int = 0  # linear warmup, then cosine down to zero
    ema_decay: float | None = None  # evaluate and save an exponential moving average of the weights
    clip_norm: float | None = None  # clip gradients to this total norm
    train_eval_images: int | None = 2000  # also evaluate on this many train images, to show overfitting
    classes: tuple[str, ...] | None = None  # train and evaluate on images of these classes only, e.g. ("CAT", "DOG"); None uses every image
    tune: Tune | None = None  # makes this a tuning setup: train runs Optuna trials of it instead of one run

    def __post_init__(self):
        for pair in self.pairs:
            assert pair.first in self.encoders and pair.second in self.encoders, f"pair {pair.first}-{pair.second} uses an encoder the setup does not have"
        for query, target in self.evaluate:
            assert query in self.encoders and target in self.encoders, f"search {query}->{target} uses an encoder the setup does not have"
        assert self.evaluate, "a setup needs at least one search to evaluate"
        assert split_key(self.select)[1] in METRICS, f"unknown selection {self.select}"
        assert metric(self.select).per_epoch, f"{self.select} is not computed every epoch, so it cannot pick the best model"
        assert self.batch in BATCHES, f"unknown batch {self.batch}"

    def described(self):
        # The setup as plain values, for run_config.json and to check that a checkpoint is resumed by the same setup.
        def plain(value):
            if callable(value):
                return value.__name__
            if isinstance(value, dict):
                return {key: plain(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [plain(item) for item in value]
            return value if isinstance(value, (int, float, str, bool, type(None))) else str(value)
        # tune is left out: it says how to search, not how a run trains, and each trial is a run without it.
        return plain({key: value for key, value in asdict(self).items() if key != "tune"})

    def with_value(self, key, value):
        # A copy with one setting changed, as Tune.space names it: "weight_decay" is a Setup field; "image.learning_rate" a field
        # of the image encoder, and "image.dropout", which is not one, an argument of its model's class; "pairs.0.temperature" a field of the first pair.
        first, _, rest = key.partition(".")
        if first in self.encoders:
            encoder = self.encoders[first]
            if rest in {item.name for item in fields(encoder)}:
                encoder = replace(encoder, **{rest: value})
            elif rest in inspect.signature(ARCHITECTURES[encoder.architecture]).parameters:
                encoder = replace(encoder, options={**encoder.options, rest: value})
            else:
                raise SystemExit(f"{key!r} is neither an Encoder field nor an argument of {encoder.architecture}")
            return replace(self, encoders={**self.encoders, first: encoder})
        if first == "pairs":
            index, name = rest.split(".")
            pairs = list(self.pairs)
            pairs[int(index)] = replace(pairs[int(index)], **{name: value})
            return replace(self, pairs=pairs)
        if first not in {item.name for item in fields(self)}:
            raise SystemExit(f"{key!r} is neither a Setup field nor an encoder ({', '.join(self.encoders)})")
        return replace(self, **{key: value})
