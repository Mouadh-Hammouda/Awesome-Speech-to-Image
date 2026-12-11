"""The results folder of one run of a setup: its weights, checkpoint, config and metrics log, how a model is loaded from them,
and how its metrics and best result are read back as values."""

import csv
import dataclasses
import json
import time
from pathlib import Path

import torch

from dataset.split import Split
from runs.evaluation import search_name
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


def column(split, search, metric):
    # The training_metrics.csv column of one metric, e.g. "val audio->image R@1"; search names hold no spaces, metric names may.
    return f"{split} {search} {metric}"


def parse_column(key):
    # (split, search, metric) of a column made by column, None for any other column.
    parts = key.split(" ", 2)
    return tuple(parts) if len(parts) == 3 and parts[0] in ("val", "train") else None


@dataclasses.dataclass
class History:
    # Every logged epoch, one list per value; results is {split: {search: {metric: [values]}}}, val searches in the setup's order.
    epochs: list
    seconds: list
    lr: list
    loss: list
    temperatures: dict
    results: dict
    # The training loss on val batches, without augmentation; None for a run logged before it was.
    val_loss: list = None

    def searches(self):
        # The val searches, the first being the one that selects the best model.
        return list(self.results.get("val", {}))


@dataclasses.dataclass
class Best:
    # The best epoch so far, the search that selected it, that search's metrics, and the metrics of every search.
    epoch: int
    search: str
    metrics: dict
    results: dict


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

    def history(self):
        # None when no epoch has been logged yet.
        if not self.metrics_file.exists():
            return None
        with open(self.metrics_file, newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return None
        values = {key: [float(row[key]) if row[key] else float("nan") for row in rows] for key in rows[0]}
        history = History([int(epoch) for epoch in values["epoch"]], values.get("seconds", []), values.get("lr", []), values.get("loss", []), {}, {}, values.get("val loss"))
        for key, series in values.items():
            if key.startswith("temperature "):
                history.temperatures[key.removeprefix("temperature ")] = series
            elif parse_column(key):
                split, search, metric = parse_column(key)
                history.results.setdefault(split, {}).setdefault(search, {})[metric] = series
        return history

    def best(self):
        # None while the run has no best epoch yet.
        config = self.config()
        best = dict(config.get("best val") or {})
        if not best:
            return None
        epoch = best.pop("epoch")
        search = search_name(config["evaluate"][0]) if config.get("evaluate") else next(iter(best))
        return Best(epoch, search, best.get(search, {}), best)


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
            # A file with a single "model" is from the earlier training, which saved only the encoder it trained.
            key = f"{modality}_encoder" if f"{modality}_encoder" in saved else "model" if modality in model.trained() else None
            if has_weights(model.encoders[modality]) and key in saved:
                model.evaluated(modality).load_state_dict(saved[key])
                loaded.append(modality)
        return loaded

    def load(self, cache=None):
        # The model ready for search: what model.pt holds, and the start weights of encoders it does not hold.
        # A setup that trains nothing (e.g. speech_to_image) needs no model.pt. cache defaults to files on disk.
        model = TrainedModel(self.setup, self.classes, cache or FileCache())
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

    def results(self):
        # This run's folder, read back as values.
        return Results(self.folder)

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


class FileCache:
    # Cached embeddings as .pt files on disk; a file's modification time is when it was written.
    def written(self, file):
        return file.stat().st_mtime if file.exists() else None

    def read(self, file):
        return torch.load(file, map_location=device)

    def write(self, file, embeddings):
        torch.save(embeddings.cpu(), file)


class MemoryCache:
    # Cached embeddings kept in memory under the file names FileCache would use, for tests.
    def __init__(self):
        self.entries = {}

    def written(self, file):
        return self.entries[file][0] if file in self.entries else None

    def read(self, file):
        return self.entries[file][1].to(device)

    def write(self, file, embeddings):
        self.entries[file] = time.time(), embeddings.cpu()


class TrainedModel(Model):
    # A model loaded by Run.load: also hands out the Splits of the classes it was trained on (all for None), their cached
    # unit embeddings, and where results about one of its encoders go.
    def __init__(self, setup, classes, cache):
        super().__init__(setup)
        self.classes, self.cache = classes, cache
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
        written = self.cache.written(file)
        if written is not None and written > self.sources[modality].stat().st_mtime:
            return data, self.cache.read(file)
        embeddings = self.embed_all(modality, data)
        self.cache.write(file, embeddings)
        return data, embeddings


def load_trained(setup_name, class_names=None):
    # The model a setup trained, ready for search. class_names picks a run on only some classes, e.g. ("CAT", "DOG").
    return Run(load_setup(setup_name), setup_name, class_names).load()
