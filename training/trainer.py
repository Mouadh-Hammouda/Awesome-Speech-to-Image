"""Trains any setup from training/setups/: contrastive pairs, evaluation, model selection, logging, and checkpoint resume."""

import math
import random
import time

import torch

from data_processing.dataset import Split
from data_processing.modality import MODALITIES
from tools.plots import plot_confusion, plot_run
from training.console import TrainingDisplay
from training.losses import contrastive
from training.evaluation import CLASS_NAMES, PRECISION_K, Search, describe, embed, evaluate, search_name
from training.model import Model, device
from training.run import Run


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
            if MODALITIES[modality].per_row:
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


def train(setup, name):
    torch.manual_seed(setup.seed)
    random.seed(setup.seed)
    run = Run(setup, name, setup.classes)

    print("Loading data...", flush=True)
    train_data, val_data = Split("train", setup.classes), Split("val", setup.classes)
    model = Model(setup)
    run.load_start(model)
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

    if setup.ema_decay is not None:
        model.keep_average(setup.ema_decay)
    steps_per_epoch = len(epoch_batches(setup, train_data))
    optimizer, scheduler = build_optimizer(model, steps_per_epoch)
    half = device.type == "cuda" and any(setup.encoders[modality].precision == "float16" for modality in model.trained())
    scaler = torch.amp.GradScaler(device.type, enabled=half)

    # An interrupted run picks up from the checkpoint saved after its last finished epoch.
    resumed = run.resume(model, optimizer, scheduler, scaler)
    if resumed:
        start_epoch, best_score, best_epoch = resumed
        print(f"resuming from {run.checkpoint_file} at epoch {start_epoch} (best {describe_score(setup, best_score)})", flush=True)
    else:
        start_epoch, best_score, best_epoch = 1, None, 0
        run.write_config(model)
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
            run.log(row)
            plot_run(run.folder)

            display.write(f"epoch {epoch}/{setup.epochs} | {seconds:.0f}s | lr {learning_rate:.2e} | loss {train_loss:.3f}" + "".join(f" | {key} {value:.4f}" for key, value in temperatures.items()))
            print_results(display, setup, results, train_results)
            score = selection_score(setup, results)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                run.save_best(model, epoch, results)
                display.write(f"saved best model to {run.model_file} ({describe_score(setup, best_score)})")
            run.save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_score, best_epoch)

    # Confusion matrix of the first search, by the saved best model.
    run.load_best(model)
    output_image = run.folder / "val_confusion_matrix.png"
    search = Search(val_data, embed(model, val_data, setup.evaluate[0]), *setup.evaluate[0])
    plot_confusion(search.confusion(), [*CLASS_NAMES, "OTHER"], output_image, f"val {search_name(setup.evaluate[0])}: classes of the top-{PRECISION_K} results, best model (epoch {best_epoch})")
    print(f"\nBest epoch {best_epoch}: {describe_score(setup, best_score)}, saved to {run.model_file}; curves and confusion matrix in {run.folder}/")
