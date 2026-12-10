"""The results folder of one run of a setup: its weights, checkpoint, config and metrics log, and how a model is loaded from them."""

import csv
import dataclasses
import json
from pathlib import Path

import torch

from training.model import Model, device, load_setup

RESULTS_DIR = Path("results")


def class_suffix(class_names=None):
    return "all" if class_names is None else "_".join(sorted(name.lower() for name in class_names))


def describe_setup(setup):
    # The setup as plain values, for run_config.json and to check that a checkpoint is resumed by the same setup.
    def plain(value):
        if callable(value):
            return value.__name__
        if isinstance(value, dict):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value if isinstance(value, (int, float, str, bool, type(None))) else str(value)
    return plain(dataclasses.asdict(setup))


def encoder_weights(checkpoint, modality, file):
    key = f"{modality}_encoder"
    if key in checkpoint:
        return checkpoint[key]
    # Saved by the earlier one-script-per-model training: a single encoder, as "model".
    if "model" in checkpoint:
        return checkpoint["model"]
    raise SystemExit(f"{file} holds no {modality} encoder")


def has_weights(encoder):
    return any(True for _ in encoder.parameters())


def runs(file_name):
    # Every folder under results/ that holds file_name, earlier experiments in results/archive/ left out.
    return [file.parent for file in sorted(RESULTS_DIR.rglob(file_name)) if "archive" not in file.parts]


class Run:
    # One results folder: a setup trained on classes (None for all of them) gets its own, e.g. cat_dog/ under setup.output.
    def __init__(self, setup, name, classes=None):
        self.setup, self.name, self.classes = setup, name, classes
        self.folder = setup.output if classes is None else setup.output / class_suffix(classes)
        self.model_file = self.folder / "model.pt"
        self.checkpoint_file = self.folder / "checkpoint.pt"
        self.config_file = self.folder / "run_config.json"
        self.metrics_file = self.folder / "training_metrics.csv"

    def ready(self, file):
        # The folder is made on the first write, so loading a run never leaves an empty one behind.
        self.folder.mkdir(parents=True, exist_ok=True)
        return file

    def load_start(self, model, skip=()):
        # Each encoder's start weights, for those not in skip.
        for modality, spec in self.setup.encoders.items():
            if spec.start is not None and modality not in skip:
                model.encoders[modality].load_state_dict(encoder_weights(torch.load(spec.start, map_location=device), modality, spec.start))
                model.sources[modality] = spec.start

    def load_best(self, model):
        # The weights model.pt holds, into the encoders that are evaluated; returns the modalities it held.
        saved = torch.load(self.model_file, map_location=device)
        loaded = []
        for modality in model.encoders:
            # A file with a single "model" is from the earlier training, which saved only the encoder it trained.
            key = f"{modality}_encoder" if f"{modality}_encoder" in saved else "model" if modality in model.trained() else None
            if has_weights(model.encoders[modality]) and key in saved:
                model.evaluated(modality).load_state_dict(saved[key])
                model.sources[modality] = self.model_file
                loaded.append(modality)
        return loaded

    def load(self):
        # The model ready for search: what model.pt holds, and the start weights of encoders it does not hold.
        # A setup that trains nothing (e.g. speech_to_image) needs no model.pt.
        model = Model(self.setup)
        if not self.model_file.exists() and model.trained():
            raise SystemExit(f"{self.model_file} does not exist: train it with python3 train.py {self.name}" + (f" --classes {' '.join(self.classes)}" if self.classes else ""))
        loaded = self.load_best(model) if self.model_file.exists() else []
        self.load_start(model, skip=loaded)
        for modality, encoder in model.encoders.items():
            if has_weights(encoder) and modality not in model.sources:
                raise SystemExit(f"setup {self.name} has no weights for its {modality} encoder")
        model.name, model.class_names, model.run = self.name, self.classes, self
        return model.eval()

    def write_config(self, model, best=None):
        # What the run was, its encoders, and its best val result so far.
        architectures = {modality: encoder.architecture() if hasattr(encoder, "architecture") else {"parameters": sum(p.numel() for p in encoder.parameters())} for modality, encoder in model.encoders.items()}
        content = {"setup": self.name, **describe_setup(self.setup), "architectures": architectures}
        if best:
            content["best val"] = best
        self.ready(self.config_file).write_text(json.dumps(content, indent=2) + "\n")

    def save_best(self, model, epoch, results):
        best = {"epoch": epoch, **results}
        torch.save({**model.state(), "metrics": best}, self.ready(self.model_file))
        self.write_config(model, best)

    def save_checkpoint(self, model, optimizer, scheduler, scaler, epoch, best_score, best_epoch):
        # The latest training state, saved every epoch so an interrupted run picks up where it left off.
        trained = {f"{modality}_encoder": model.encoders[modality].state_dict() for modality in model.trained()}
        ema = {"ema": model.ema.state_dict()} if model.ema is not None else {}
        torch.save({**trained, **ema, "temperatures": model.temperatures.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "best_score": list(best_score), "best_epoch": best_epoch, "settings": describe_setup(self.setup)}, self.ready(self.checkpoint_file))

    def resume(self, model, optimizer, scheduler, scaler):
        # The next epoch, the best score so far, and the epoch it was reached; None when there is no checkpoint to resume.
        if not self.checkpoint_file.exists():
            return None
        checkpoint = torch.load(self.checkpoint_file, map_location=device)
        # Patience only decides when to stop, so it may change between runs without breaking the resume.
        def training_settings(values):
            return {key: value for key, value in (values or {}).items() if key != "patience"}
        if training_settings(checkpoint.get("settings")) != training_settings(describe_setup(self.setup)):
            raise SystemExit(f"{self.checkpoint_file} was saved by a different setup or other settings; use the same ones to resume, or move its folder aside to start a fresh run.")
        for modality in model.trained():
            model.encoders[modality].load_state_dict(checkpoint[f"{modality}_encoder"])
        if model.ema is not None:
            model.ema.load_state_dict(checkpoint["ema"])
        model.temperatures.load_state_dict(checkpoint["temperatures"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        return checkpoint["epoch"] + 1, tuple(checkpoint["best_score"]), checkpoint["best_epoch"]

    def log(self, row):
        # Appends one epoch to training_metrics.csv.
        is_new = not self.metrics_file.exists()
        with open(self.ready(self.metrics_file), "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if is_new:
                writer.writeheader()
            writer.writerow({key: value if isinstance(value, int) else float(f"{value:.6g}") for key, value in row.items()})

    def embeddings(self, model, modality, split, embed):
        # A split's embeddings, cached next to the file the encoder was loaded from, which is another run's model.pt
        # when the encoder starts from one. They are out of date once that file has been retrained.
        source = model.sources[modality]
        suffix = "" if self.classes is None else f"_{class_suffix(self.classes)}"
        cache_file = source.parent / f"{split}_{modality}_embeddings{suffix}.pt"
        if cache_file.exists() and cache_file.stat().st_mtime > source.stat().st_mtime:
            return torch.load(cache_file, map_location=device)
        embeddings = embed()
        torch.save(embeddings.cpu(), cache_file)
        return embeddings


def load_trained(setup_name, class_names=None):
    # The model a setup trained, ready for search. class_names picks a run on only some classes, e.g. ("CAT", "DOG").
    return Run(load_setup(setup_name), setup_name, class_names).load()
