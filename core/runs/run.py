"""The results folder of one run of a setup: its weights, checkpoint, config and metrics log, how a model is loaded from them,
and how its metrics and best result are read back as values."""

import csv
import dataclasses
import json
from pathlib import Path

import torch

from core.dataset.split import Split
from core.runs.evaluation import search_name
from core.training.model import Model, device, load_setup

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
    described = plain(dataclasses.asdict(setup))
    # An encoder without options is described as before they existed, so older checkpoints still resume.
    for encoder in described["encoders"].values():
        if not encoder["options"]:
            del encoder["options"]
    return described


def encoder_weights(checkpoint, modality, file):
    if f"{modality}_encoder" not in checkpoint:
        raise SystemExit(f"{file} holds no {modality} encoder")
    return checkpoint[f"{modality}_encoder"]


def has_weights(encoder):
    return any(True for _ in encoder.parameters())


def column(split, search, metric):
    # The training_metrics.csv column of one metric, e.g. "val audio->image R@1"; search names hold no spaces, metric names may.
    return f"{split} {search} {metric}"


class Results:
    # A results folder read back as values; Run writes it. Reads any folder, e.g. one of runs(...), without its setup.
    def __init__(self, folder):
        self.folder = Path(folder)
        self.config_file = self.folder / "run_config.json"
        self.metrics_file = self.folder / "training_metrics.csv"

    def config(self):
        return json.loads(self.config_file.read_text()) if self.config_file.exists() else {}

    def setup_name(self):
        return self.config().get("setup")

    def searches(self):
        # The val searches, the first being the one that selects the best model.
        return [search_name(search) for search in self.config().get("evaluate", [])]

    def history(self):
        # Every logged epoch as {column: [values]}, e.g. "epoch", "loss", column("val", search, metric); None before the first.
        if not self.metrics_file.exists():
            return None
        with open(self.metrics_file, newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return None
        return {key: [float(row[key]) if row[key] else float("nan") for row in rows] for key in rows[0]}

    def best(self):
        # (epoch, the search that selected it, its metrics) of the best epoch; None while there is none.
        best = dict(self.config().get("best val") or {})
        if not best:
            return None
        search = self.searches()[0]
        return best.pop("epoch"), search, best.get(search, {})


def runs(file_name):
    # Every folder under results/ that holds file_name, earlier experiments in results/archive/ left out.
    return [file.parent for file in sorted(RESULTS_DIR.rglob(file_name)) if "archive" not in file.parts]


class Run(Results):
    # One results folder, with the setup that writes it: a setup trained on classes (None for all of them) gets its own,
    # e.g. cat_dog/ under setup.output.
    def __init__(self, setup, name, classes=None):
        super().__init__(setup.output if classes is None else setup.output / class_suffix(classes))
        self.setup, self.name, self.classes = setup, name, classes
        self.model_file = self.folder / "model.pt"
        self.checkpoint_file = self.folder / "checkpoint.pt"
        self.evaluation_file = self.folder / "evaluation.csv"

    def ready(self, file):
        # The folder is made on the first write, so loading a run never leaves an empty one behind.
        self.folder.mkdir(parents=True, exist_ok=True)
        return file

    def load_start(self, model, skip=()):
        # Each encoder's start weights, for those not in skip; returns the modalities loaded.
        loaded = []
        for modality, spec in self.setup.encoders.items():
            if spec.start is not None and modality not in skip:
                model.encoders[modality].load_state_dict(encoder_weights(torch.load(spec.start, map_location=device), modality, spec.start))
                loaded.append(modality)
        return loaded

    def load_best(self, model):
        # The weights model.pt holds, into the encoders that are evaluated; returns the modalities it held.
        saved = torch.load(self.model_file, map_location=device)
        loaded = []
        for modality in model.encoders:
            if has_weights(model.encoders[modality]) and f"{modality}_encoder" in saved:
                model.evaluated(modality).load_state_dict(saved[f"{modality}_encoder"])
                loaded.append(modality)
        return loaded

    def load(self):
        # The model ready for search: what model.pt holds, and the start weights of encoders it does not hold.
        # A setup that trains nothing (e.g. speech_to_image) needs no model.pt.
        model = TrainedModel(self.setup, self.classes)
        if not self.model_file.exists() and model.trained():
            raise SystemExit(f"{self.model_file} does not exist: train it with python3 -m scripts.train {self.name}" + (f" --classes {' '.join(self.classes)}" if self.classes else ""))
        loaded = self.load_best(model) if self.model_file.exists() else []
        started = self.load_start(model, skip=loaded)
        model.sources = {modality: self.model_file for modality in loaded}
        model.sources.update({modality: self.setup.encoders[modality].start for modality in started})
        for modality, encoder in model.encoders.items():
            if has_weights(encoder) and modality not in model.sources:
                raise SystemExit(f"setup {self.name} has no weights for its {modality} encoder")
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
                    "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch, "settings": describe_setup(self.setup)}, self.ready(self.checkpoint_file))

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
        return checkpoint["epoch"] + 1, checkpoint["best_score"], checkpoint["best_epoch"]

    def log(self, epoch, seconds, lr, loss, temperatures, val, train=None, val_loss=None):
        # Appends one epoch to training_metrics.csv; temperatures is {pair: value}, val and train are {search: {metric: value}}.
        row = {"epoch": epoch, "seconds": seconds, "lr": lr, "loss": loss, **({"val loss": val_loss} if val_loss is not None else {}),
               **{f"temperature {pair}": value for pair, value in temperatures.items()}}
        for split, split_results in (("val", val), ("train", train or {})):
            row.update({column(split, search, metric): value for search, metrics in split_results.items() for metric, value in metrics.items()})
        row = {key: value if isinstance(value, int) else float(f"{value:.6g}") for key, value in row.items()}
        rows = []
        if self.metrics_file.exists():
            with open(self.metrics_file, newline="") as file:
                rows = list(csv.DictReader(file))
        # A column that earlier epochs lack (e.g. a metric added since a resumed run began) is added, empty in their rows.
        fields = list(dict.fromkeys([*(rows[0] if rows else []), *row]))
        rewrite = not rows or len(fields) > len(rows[0])
        with open(self.ready(self.metrics_file), "w" if rewrite else "a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if rewrite:
                writer.writeheader()
                writer.writerows(rows)
            writer.writerow(row)


    def write_evaluation(self, results):
        # evaluation.csv: one row per split and search, one column per metric, from the best model (or the encoders as they start).
        # results is {split: {search: {metric: value}}}.
        rows = [{"split": split, "search": search, **metrics} for split, split_results in results.items() for search, metrics in split_results.items()]
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(self.ready(self.evaluation_file), "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows({key: value if isinstance(value, (int, str)) else float(f"{value:.6g}") for key, value in row.items()} for row in rows)
        return self.evaluation_file


class TrainedModel(Model):
    # A model loaded by Run.load: also hands out the Splits of the classes it was trained on (all for None), their cached
    # unit embeddings, and where results about one of its encoders go.
    def __init__(self, setup, classes):
        super().__init__(setup)
        self.classes = classes
        # The file each encoder's weights were loaded from, set by Run.load.
        self.sources = {}

    def split(self, split):
        return Split(split, self.classes)

    def output_file(self, modality, name):
        # Next to the weights the encoder was loaded from, which are another run's model.pt when it starts from one.
        return self.sources[modality].parent / name

    def embedded(self, split, modality):
        # A split's Split and the unit embeddings of its inputs of a modality, cached next to the encoder's weights.
        # They are out of date once those weights have been retrained.
        data = self.split(split)
        suffix = "" if self.classes is None else f"_{class_suffix(self.classes)}"
        file = self.output_file(modality, f"{split}_{modality}_embeddings{suffix}.pt")
        if file.exists() and file.stat().st_mtime > self.sources[modality].stat().st_mtime:
            return data, torch.load(file, map_location=device)
        embeddings = self.embed_all(modality, data)
        torch.save(embeddings.cpu(), file)
        return data, embeddings


def load_trained(setup_name, class_names=None):
    # The model a setup trained, ready for search. class_names picks a run on only some classes, e.g. ("CAT", "DOG").
    return Run(load_setup(setup_name), setup_name, class_names).load()
