"""A setup's encoders together, as built for training and search, and the state they save; core/runs/run.py decides the files."""

import contextlib
import importlib
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import setups
from models import build_encoder
from core.device import get_device
from core.dataset.modality import MODALITIES
from core.training.losses import LearnableTemperature

EVAL_BATCH_SIZE = 256

device = get_device()


def load_setup(name):
    # A setup is the SETUP in setups/<name>.py.
    try:
        return importlib.import_module(f"setups.{name}").SETUP
    except ModuleNotFoundError as error:
        if error.name != f"setups.{name}":
            raise
        names = sorted(path.stem for path in Path(setups.__file__).parent.glob("*.py") if path.stem != "__init__")
        raise SystemExit(f"no setup called {name}; the setups are: {', '.join(names)}")


def pair_name(pair):
    return f"{pair.first}-{pair.second}"


def autocast():
    # bfloat16 mixed precision on CUDA, for every encoder; everything else trains in float32.
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def warmed_up_average(decay):
    # A moving average whose decay grows with the steps averaged, (1 + steps) / (10 + steps), up to decay. A fixed decay
    # keeps the random start in the average for about 1 / (1 - decay) steps: 0.999 left a 450-step run at chance.
    def update(averaged, current, steps):
        get_ema_multi_avg_fn(min(decay, (1 + steps.item()) / (10 + steps.item())))(averaged, current, steps)
    return update


class Model(nn.Module):
    # The encoders keyed by modality, the learned temperatures of the pairs, and, when the setup keeps one, the moving average.
    def __init__(self, setup):
        super().__init__()
        self.setup = setup
        self.encoders = nn.ModuleDict({modality: build_encoder(spec.architecture, spec.options) for modality, spec in setup.encoders.items()})
        self.temperatures = nn.ModuleDict({pair_name(pair): LearnableTemperature(pair.temperature) for pair in setup.pairs})
        for modality in self.frozen():
            self.encoders[modality].requires_grad_(False)
        for modality in self.encoders:
            if MODALITIES[modality].channels_last and device.type == "cuda":
                self.encoders[modality].to(memory_format=torch.channels_last)
        # Made here rather than when training starts, so a checkpoint always finds it to restore into.
        self.ema = nn.ModuleDict({modality: AveragedModel(self.encoders[modality], multi_avg_fn=warmed_up_average(setup.ema_decay), use_buffers=True) for modality in self.trained()}) if setup.ema_decay is not None else None
        self.to(device)

    def frozen(self):
        return [modality for modality, spec in self.setup.encoders.items() if spec.frozen]

    def has_weights(self, modality):
        # The stored caption vectors' encoder has none.
        return any(True for _ in self.encoders[modality].parameters())

    def trained(self):
        # Frozen encoders and those without weights are never trained.
        return [modality for modality, spec in self.setup.encoders.items() if not spec.frozen and self.has_weights(modality)]

    def update_average(self):
        if self.ema is not None:
            for modality, average in self.ema.items():
                average.update_parameters(self.encoders[modality])

    def train(self, mode=True):
        # Frozen encoders always stay in eval mode, so their batch norm statistics and dropout never change.
        super().train(mode)
        for modality in self.frozen():
            self.encoders[modality].eval()
        if self.ema is not None:
            self.ema.eval()
        return self

    def temperature(self, pair):
        return self.temperatures[pair_name(pair)]()

    def evaluated(self, modality):
        # The weights used outside training: the moving average when the setup keeps one and it has averaged a step. Until
        # then it is still the copy of the random start, and the encoder is evaluated, and loaded into, in its place.
        if self.ema is not None and modality in self.ema and self.ema[modality].n_averaged:
            return self.ema[modality].module
        return self.encoders[modality]

    def embed(self, modality, inputs, training=False):
        # Unit vectors of raw inputs from core.dataset.split.Split.inputs, augmented in training when the encoder has an augment.
        spec, kind = self.setup.encoders[modality], MODALITIES[modality]
        inputs = kind.to(inputs, device)
        encoder = self.encoders[modality] if training else self.evaluated(modality)
        inputs = spec.augment(inputs) if training and spec.augment is not None else kind.prepare(inputs)
        with autocast():
            return kind.encode(encoder, inputs, training)

    @torch.no_grad()
    def embed_query(self, modality, query):
        # The unit vector of one live query: a mono waveform at SAMPLE_RATE for "audio", a typed caption for "text".
        was_training = self.training
        self.eval()
        embedding = self.embed(modality, MODALITIES[modality].query(query))[0]
        self.train(was_training)
        return embedding

    @torch.no_grad()
    def embed_all(self, modality, data, indices=None):
        # Every input of a modality in a Split, or those at indices, embedded in the modality's eval order and returned in the order of indices.
        was_training = self.training
        self.eval()
        indices = torch.arange(data.count(modality)) if indices is None else indices
        order = MODALITIES[modality].eval_order(data, indices)
        embeddings = torch.cat([self.embed(modality, data.inputs(modality, indices[batch])) for batch in order.split(EVAL_BATCH_SIZE)])
        embeddings = torch.empty_like(embeddings).index_copy_(0, order.to(device), embeddings)
        self.train(was_training)
        return embeddings

    def state(self):
        # Everything needed to use the model on its own, frozen encoders included; the moving average when there is one.
        state = {f"{modality}_encoder": self.evaluated(modality).state_dict() for modality in self.encoders}
        state["temperatures"] = self.temperatures.state_dict()
        return state

    def load_state(self, saved, modalities=None):
        # What state() saved, here or in another run, into the evaluated encoders with weights, of modalities or all; returns the modalities it held.
        loaded = [modality for modality in (self.encoders if modalities is None else modalities) if self.has_weights(modality) and f"{modality}_encoder" in saved]
        for modality in loaded:
            self.evaluated(modality).load_state_dict(saved[f"{modality}_encoder"])
        return loaded

    def checkpoint(self):
        # Everything training changes, to resume it: the encoders being trained, the moving average and the temperatures.
        ema = {"ema": self.ema.state_dict()} if self.ema is not None else {}
        return {**{f"{modality}_encoder": self.encoders[modality].state_dict() for modality in self.trained()}, **ema, "temperatures": self.temperatures.state_dict()}

    def restore(self, checkpoint):
        for modality in self.trained():
            self.encoders[modality].load_state_dict(checkpoint[f"{modality}_encoder"])
        if self.ema is not None:
            self.ema.load_state_dict(checkpoint["ema"])
        self.temperatures.load_state_dict(checkpoint["temperatures"])

