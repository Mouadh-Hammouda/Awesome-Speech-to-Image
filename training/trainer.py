"""Trains any setup from training/setups/: contrastive pairs, evaluation, model selection, logging, and checkpoint resume."""

import csv
import dataclasses
import json
import math
import random
import time

import torch

from common import CLASSES, model_file
from data_processing.dataset import ROW_MODALITIES, Split
from tools.plots import plot_confusion, plot_run
from training.console import TrainingDisplay
from training.losses import contrastive
from training.metrics import PRECISION_K, class_confusion, describe, search_metrics, summarise
from training.model import Model, device, encoder_weights, pair_name

# Queries are scored against all targets this many at a time, so 10,000 x 10,000 score matrices never sit in memory at once.
EVAL_CHUNK_SIZE = 2048
CLASS_NAMES = list(CLASSES)


def search_name(search):
    return "->".join(search)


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


def epoch_batches(setup, data):
    # (images, rows) of every full batch of an epoch; see Setup.batch.
    if setup.batch == "rows":
        rows = torch.randperm(data.count("text"))
        return [(data.caption_images[batch], batch) for batch in rows.split(setup.batch_size) if len(batch) == setup.batch_size]
    images = torch.randperm(data.count("image"))
    batches = [batch for batch in images.split(setup.batch_size) if len(batch) == setup.batch_size]
    if setup.batch == "images":
        return [(batch, torch.tensor([random.choice(data.image_rows[image]) for image in batch.tolist()])) for batch in batches]
    return [(batch, torch.tensor([row for image in batch.tolist() for row in data.image_rows[image]])) for batch in batches]


def train_epoch(model, optimizer, scheduler, scaler, data, display):
    setup = model.setup
    model.train()
    paired = list(dict.fromkeys(modality for pair in setup.pairs for modality in (pair.first, pair.second)))
    batches, total_loss = epoch_batches(setup, data), 0.0
    for step, (images, rows) in enumerate(batches, start=1):
        # Images come one per batch image, except in "rows" batches, where each row brings its own image.
        image_indices = data.caption_images[rows] if setup.batch == "rows" else images
        embeddings, keys = {}, {}
        for modality in paired:
            if modality in ROW_MODALITIES:
                embeddings[modality] = model.embed(modality, data.inputs(modality, rows), training=True)
                keys[modality] = (data.caption_images[rows].to(device), rows.to(device))
            else:
                embeddings[modality] = model.embed(modality, data.inputs(modality, image_indices), training=True)
                keys[modality] = (image_indices.to(device), None)
        loss = sum(contrastive(embeddings[pair.first], embeddings[pair.second], keys[pair.first], keys[pair.second], model.temperature(pair), pair.symmetric, pair.cosine_weight) for pair in setup.pairs)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if setup.clip_norm is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], setup.clip_norm)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        for temperature in model.temperatures.values():
            temperature.clamp_()
        model.update_average()
        total_loss += loss.item()
        display.batch_done(total_loss / step)
    return total_loss / len(batches)


def indices_of(data, modality, image_count):
    # The inputs of a modality that belong to the first image_count images (all when None).
    if image_count is None:
        return torch.arange(data.count(modality))
    return (data.image_of(modality) < image_count).nonzero().squeeze(1)


@torch.no_grad()
def evaluate(model, data, image_count=None):
    # The metrics of every search in setup.evaluate, keyed by search name, on the first image_count images (all by default).
    searches = model.setup.evaluate
    indices = {modality: indices_of(data, modality, image_count) for modality in dict.fromkeys(modality for search in searches for modality in search)}
    embeddings = {modality: model.embed_all(modality, data, chosen) for modality, chosen in indices.items()}
    results = {}
    for query, target in searches:
        query_images, target_images = data.image_of(query)[indices[query]].to(device), data.image_of(target)[indices[target]].to(device)
        # Its own target is the exact row when both are rows (the caption a recording is a reading of), else its image.
        both_rows = query in ROW_MODALITIES and target in ROW_MODALITIES
        query_own = indices[query].to(device) if both_rows else query_images
        target_own = indices[target].to(device) if both_rows else target_images
        query_classes, target_classes = data.image_classes.to(device)[query_images], data.image_classes.to(device)[target_images]
        chunks = []
        for start in range(0, len(query_images), EVAL_CHUNK_SIZE):
            end = start + EVAL_CHUNK_SIZE
            scores = embeddings[query][start:end] @ embeddings[target].T
            chunks.append(search_metrics(scores, query_own[start:end, None] == target_own[None, :], query_classes[start:end], target_classes))
        results[search_name((query, target))] = summarise(chunks, CLASS_NAMES)
    return results


@torch.no_grad()
def confusion(model, data, search):
    # Rows: the main class of the query's image; columns: the share (%) of its top PRECISION_K targets in each class.
    query, target = search
    query_embeddings, target_embeddings = model.embed_all(query, data), model.embed_all(target, data)
    main_classes = data.image_main_classes.to(device)
    return class_confusion(query_embeddings, target_embeddings, main_classes[data.image_of(query).to(device)], main_classes[data.image_of(target).to(device)], len(CLASS_NAMES) + 1)


def selection_score(setup, results):
    # Higher is better; median rank, when chosen, has R@10 break its ties.
    metrics = results[search_name(setup.evaluate[0])]
    if setup.select == "median rank":
        return (-metrics["median rank"], metrics["R@10"])
    return (metrics[setup.select],)


def describe_score(setup, score):
    name = search_name(setup.evaluate[0])
    return f"{name} " + (f"median rank {-score[0]:.0f}, R@10 {score[1]:.1f}" if setup.select == "median rank" else f"{setup.select} {score[0]:.1f}")


def print_results(display, setup, results, train_results=None):
    width = max(len(search_name(search)) for search in setup.evaluate)
    for name, metrics in results.items():
        train = f" | train R@1 {train_results[name]['R@1']:.1f}" if train_results else ""
        display.write(f"    {name:<{width}} {describe(metrics)}{train}")


def build_optimizer(model, steps_per_epoch):
    setup = model.setup
    groups = []
    for modality in model.trained():
        parameters, learning_rate = list(model.encoders[modality].parameters()), setup.encoders[modality].learning_rate
        # Weight decay on the weight matrices only, never on biases and batch norm.
        groups.append({"params": [p for p in parameters if p.ndim >= 2], "lr": learning_rate, "weight_decay": setup.weight_decay})
        groups.append({"params": [p for p in parameters if p.ndim < 2], "lr": learning_rate, "weight_decay": 0.0})
    if len(model.temperatures):
        # The temperatures learn at the fastest encoder's rate, without weight decay, which would pull them towards 1.
        groups.append({"params": list(model.temperatures.parameters()), "lr": max(group["lr"] for group in groups), "weight_decay": 0.0})
    optimizer = torch.optim.AdamW(groups)
    # Linear warmup from zero, then a cosine curve down to zero, stepped once per batch.
    warmup, total = setup.warmup_epochs * steps_per_epoch, setup.epochs * steps_per_epoch
    factor = lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def log_metrics(log_file, row):
    # Appends one epoch to the CSV.
    is_new = not log_file.exists()
    with open(log_file, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow({key: value if isinstance(value, int) else float(f"{value:.6g}") for key, value in row.items()})


def write_run_config(folder, name, model, best=None):
    # run_config.json: what the run was, its encoders, and its best val result so far.
    architectures = {modality: encoder.architecture() if hasattr(encoder, "architecture") else {"parameters": sum(p.numel() for p in encoder.parameters())} for modality, encoder in model.encoders.items()}
    content = {"setup": name, **describe_setup(model.setup), "architectures": architectures}
    if best:
        content["best val"] = best
    (folder / "run_config.json").write_text(json.dumps(content, indent=2) + "\n")


def resume(model, optimizer, scheduler, scaler, checkpoint_file, settings):
    # Returns the next epoch, the best score so far, and the epoch it was reached.
    checkpoint = torch.load(checkpoint_file, map_location=device)
    # Patience only decides when to stop, so it may change between runs without breaking the resume.
    def training_settings(values):
        return {key: value for key, value in (values or {}).items() if key != "patience"}
    if training_settings(checkpoint.get("settings")) != training_settings(settings):
        raise SystemExit(f"{checkpoint_file} was saved by a different setup or other settings; use the same ones to resume, or move its folder aside to start a fresh run.")
    for modality in model.trained():
        model.encoders[modality].load_state_dict(checkpoint[f"{modality}_encoder"])
    if model.ema is not None:
        model.ema.load_state_dict(checkpoint["ema"])
    model.temperatures.load_state_dict(checkpoint["temperatures"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint["epoch"] + 1, tuple(checkpoint["best_score"]), checkpoint["best_epoch"]


def train(setup, name):
    torch.manual_seed(setup.seed)
    random.seed(setup.seed)
    output_file = model_file(setup.output, setup.classes)
    folder, checkpoint_file = output_file.parent, output_file.with_name("checkpoint.pt")

    print("Loading data...", flush=True)
    train_data, val_data = Split("train", setup.classes), Split("val", setup.classes)
    model = Model(setup)
    for modality, spec in setup.encoders.items():
        if spec.start is not None:
            model.encoders[modality].load_state_dict(encoder_weights(torch.load(spec.start, map_location=device), modality, spec.start))
    print(f"setup: {name} | classes: {', '.join(setup.classes) if setup.classes else 'all'} | on {device}", flush=True)
    print(f"train: {train_data.count('image'):,} images, {train_data.count('text'):,} captions | val: {val_data.count('image'):,} images, {val_data.count('text'):,} captions", flush=True)
    for modality, spec in setup.encoders.items():
        parameters = sum(p.numel() for p in model.encoders[modality].parameters())
        state = "frozen" if modality not in model.trained() else f"lr {spec.learning_rate:.0e}"
        start = f"from {spec.start}" if spec.start else "random start" if parameters else "stored caption vectors"
        print(f"    {modality}: {spec.architecture}, {parameters:,} parameters, {start}, {state}", flush=True)

    if not model.trained():
        # Nothing to train: the encoders are only evaluated as they start.
        with TrainingDisplay(0, 1, 0) as display:
            print_results(display, setup, evaluate(model, val_data))
        print(f"nothing to train in {name}: search with it straight away, e.g. python3 retrieval/search_images_by_speech.py")
        return

    folder.mkdir(parents=True, exist_ok=True)
    if setup.ema_decay is not None:
        model.keep_average(setup.ema_decay)
    steps_per_epoch = len(epoch_batches(setup, train_data))
    optimizer, scheduler = build_optimizer(model, steps_per_epoch)
    half = device.type == "cuda" and any(setup.encoders[modality].precision == "float16" for modality in model.trained())
    scaler = torch.amp.GradScaler(device.type, enabled=half)
    settings = describe_setup(setup)

    # The latest training state, saved every epoch so an interrupted run picks up where it left off.
    if checkpoint_file.exists():
        start_epoch, best_score, best_epoch = resume(model, optimizer, scheduler, scaler, checkpoint_file, settings)
        print(f"resuming from {checkpoint_file} at epoch {start_epoch} (best {describe_score(setup, best_score)})", flush=True)
    else:
        start_epoch, best_score, best_epoch = 1, None, 0
        write_run_config(folder, name, model)
        if any(spec.start for spec in setup.encoders.values()):
            print("before training", flush=True)
            with TrainingDisplay(0, 1, 0) as display:
                print_results(display, setup, evaluate(model, val_data))

    with TrainingDisplay(setup.epochs, start_epoch, steps_per_epoch) as display:
        for epoch in range(start_epoch, setup.epochs + 1):
            # Checked before training, so a resumed run that had already run out of patience stops straight away.
            if setup.patience is not None and epoch - 1 - best_epoch >= setup.patience:
                display.write(f"stopping: no new best model for {setup.patience} epochs (best {describe_score(setup, best_score)} at epoch {best_epoch})")
                break
            display.start_epoch(epoch)
            epoch_start, learning_rate = time.monotonic(), scheduler.get_last_lr()[0]
            train_loss = train_epoch(model, optimizer, scheduler, scaler, train_data, display)
            display.set_stage("eval")
            results = evaluate(model, val_data)
            train_results = evaluate(model, train_data, setup.train_eval_images) if setup.train_eval_images else None
            seconds = time.monotonic() - epoch_start
            temperatures = {f"temperature {pair}": temperature().item() for pair, temperature in model.temperatures.items()}
            row = {"epoch": epoch, "seconds": seconds, "lr": learning_rate, "loss": train_loss, **temperatures}
            for split, split_results in (("val", results), ("train", train_results or {})):
                row.update({f"{split} {search} {metric}": value for search, metrics in split_results.items() for metric, value in metrics.items()})
            log_metrics(folder / "training_metrics.csv", row)
            plot_run(folder)

            display.write(f"epoch {epoch}/{setup.epochs} | {seconds:.0f}s | lr {learning_rate:.2e} | loss {train_loss:.3f}" + "".join(f" | {key} {value:.4f}" for key, value in temperatures.items()))
            print_results(display, setup, results, train_results)
            score = selection_score(setup, results)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                torch.save({**model.state(), "metrics": {"epoch": epoch, **results}}, output_file)
                write_run_config(folder, name, model, {"epoch": epoch, **results})
                display.write(f"saved best model to {output_file} ({describe_score(setup, best_score)})")
            trained = {f"{modality}_encoder": model.encoders[modality].state_dict() for modality in model.trained()}
            ema = {"ema": model.ema.state_dict()} if model.ema is not None else {}
            torch.save({**trained, **ema, "temperatures": model.temperatures.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "best_score": list(best_score), "best_epoch": best_epoch, "settings": settings}, checkpoint_file)

    # Confusion matrix of the first search, by the saved best model.
    best = torch.load(output_file, map_location=device)
    for modality in model.trained():
        model.evaluated(modality).load_state_dict(best[f"{modality}_encoder"])
    output_image = folder / "val_confusion_matrix.png"
    plot_confusion(confusion(model, val_data, setup.evaluate[0]), [*CLASS_NAMES, "OTHER"], output_image, f"val {search_name(setup.evaluate[0])}: classes of the top-{PRECISION_K} results, best model (epoch {best_epoch})")
    print(f"\nBest epoch {best_epoch}: {describe_score(setup, best_score)}, saved to {output_file}; curves and confusion matrix in {folder}/")
