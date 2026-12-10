"""A setup's encoders together, as built for training, and as loaded back from a trained model.pt."""

import contextlib
import importlib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from common import get_device, model_file
from data_processing.augment import resize
from models.encoders import build_encoder
from training.losses import LearnableTemperature

EVAL_BATCH_SIZE = 256

device = get_device()


def load_setup(name):
    # A setup is the SETUP in training/setups/<name>.py.
    try:
        return importlib.import_module(f"training.setups.{name}").SETUP
    except ModuleNotFoundError as error:
        if error.name != f"training.setups.{name}":
            raise
        names = sorted(path.stem for path in (Path(__file__).parent / "setups").glob("*.py") if path.stem != "__init__")
        raise SystemExit(f"no setup called {name}; the setups are: {', '.join(names)}")


def pair_name(pair):
    return f"{pair.first}-{pair.second}"


def encoder_weights(checkpoint, modality, file):
    key = f"{modality}_encoder"
    if key in checkpoint:
        return checkpoint[key]
    # Saved by the earlier one-script-per-model training: a single encoder, as "model".
    if "model" in checkpoint:
        return checkpoint["model"]
    raise SystemExit(f"{file} holds no {modality} encoder")


def autocast(precision):
    if precision is None or device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=getattr(torch, precision))


class Model(nn.Module):
    # The encoders keyed by modality, the learned temperatures of the pairs, and, when the setup keeps one, the moving average.
    def __init__(self, setup):
        super().__init__()
        self.setup = setup
        self.encoders = nn.ModuleDict({modality: build_encoder(spec.architecture) for modality, spec in setup.encoders.items()})
        self.temperatures = nn.ModuleDict({pair_name(pair): LearnableTemperature(pair.temperature) for pair in setup.pairs if pair.learn_temperature})
        for modality in self.frozen():
            self.encoders[modality].requires_grad_(False)
        if "image" in self.encoders and device.type == "cuda":
            self.encoders["image"].to(memory_format=torch.channels_last)
        self.ema = None
        # The file each encoder was loaded from, for caches of its embeddings.
        self.sources = {}
        self.to(device)

    def frozen(self):
        return [modality for modality, spec in self.setup.encoders.items() if spec.frozen]

    def trained(self):
        # Frozen encoders and those without weights (the stored caption vectors) are never trained.
        return [modality for modality, spec in self.setup.encoders.items() if not spec.frozen and any(True for _ in self.encoders[modality].parameters())]

    def keep_average(self, decay):
        self.ema = nn.ModuleDict({modality: AveragedModel(self.encoders[modality], multi_avg_fn=get_ema_multi_avg_fn(decay), use_buffers=True) for modality in self.trained()})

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
        name = pair_name(pair)
        return self.temperatures[name]() if name in self.temperatures else pair.temperature

    def evaluated(self, modality):
        # The weights used outside training: the moving average when the setup keeps one.
        if self.ema is not None and modality in self.ema:
            return self.ema[modality].module
        return self.encoders[modality]

    def embed(self, modality, inputs, training=False):
        # Unit vectors of raw inputs from data_processing.dataset.Split.inputs. Images are augmented in training;
        # otherwise they are resized and embedded together with their mirror image.
        spec = self.setup.encoders[modality]
        inputs = tuple(value.to(device) for value in inputs) if isinstance(inputs, tuple) else inputs.to(device)
        encoder = self.encoders[modality] if training else self.evaluated(modality)
        if training and spec.augment is not None:
            inputs = spec.augment(inputs)
        elif modality == "image":
            inputs = resize(inputs)
        with autocast(spec.precision):
            if modality == "audio":
                return encoder(*inputs).float()
            if modality == "image" and not training:
                return F.normalize(encoder(inputs).float() + encoder(inputs.flip(-1)).float(), dim=-1)
            return encoder(inputs).float()

    @torch.no_grad()
    def embed_all(self, modality, data, indices=None):
        # Every input of a modality in a Split, or those at indices; clips are batched by length so little padding is processed.
        was_training = self.training
        self.eval()
        indices = torch.arange(data.count(modality)) if indices is None else indices
        # Clips are embedded shortest first, then put back in the order of indices.
        order = torch.from_numpy(data.clip_lengths(indices)).argsort() if modality == "audio" else torch.arange(len(indices))
        embeddings = torch.cat([self.embed(modality, data.inputs(modality, indices[batch])) for batch in order.split(EVAL_BATCH_SIZE)])
        embeddings = torch.empty_like(embeddings).index_copy_(0, order.to(device), embeddings)
        self.train(was_training)
        return embeddings

    def state(self):
        # Everything needed to use the model on its own, frozen encoders included; the moving average when there is one.
        state = {f"{modality}_encoder": self.evaluated(modality).state_dict() for modality in self.encoders}
        state["temperatures"] = self.temperatures.state_dict()
        return state


def load_trained(setup_name, class_names=None):
    # The model a setup trained, ready for search. class_names picks a run on only some classes, e.g. ("CAT", "DOG").
    # A setup that trains nothing (e.g. speech_to_image) needs no model.pt: its encoders come from where they start.
    setup = load_setup(setup_name)
    model = Model(setup)
    trained_file = model_file(setup.output, class_names)
    if not trained_file.exists() and model.trained():
        raise SystemExit(f"{trained_file} does not exist: train it with python3 train.py {setup_name}" + (f" --classes {' '.join(class_names)}" if class_names else ""))
    checkpoint = torch.load(trained_file, map_location=device) if trained_file.exists() else {}
    for modality, spec in setup.encoders.items():
        if not any(True for _ in model.encoders[modality].parameters()):
            continue
        if f"{modality}_encoder" in checkpoint or (modality in model.trained() and "model" in checkpoint):
            source = trained_file
            weights = encoder_weights(checkpoint, modality, trained_file)
        elif spec.start is not None:
            source = spec.start
            weights = encoder_weights(torch.load(spec.start, map_location=device), modality, spec.start)
        else:
            raise SystemExit(f"setup {setup_name} has no weights for its {modality} encoder")
        model.encoders[modality].load_state_dict(weights)
        model.sources[modality] = source
    model.name, model.class_names = setup_name, class_names
    return model.eval()
