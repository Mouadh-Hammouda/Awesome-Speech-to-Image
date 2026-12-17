"""Trains any setup from setups/: contrastive pairs, evaluation, model selection, logging, and checkpoint resume."""

import math
import random
import time

import torch
from tqdm import tqdm

from core.dataset.split import Split
from core.training.batches import epoch_batches
from core.training.losses import contrastive
from core.runs.evaluation import Search, embed, evaluate, search_name
from metrics import PRECISION_K
from core.runs.report import CLASS_NAMES, better, formatted
from core.training.model import Model, device, pair_name
from core.runs.plots import plot_confusion, plot_run
from core.runs.run import Run

# Every run starts its random numbers from this, so the same setup draws the same batches and starting weights everywhere.
SEED = 53


def progress_bar(total):
    # One bar for the whole run; disable=None hides it when the output goes to a file, which leaves just the results.
    return tqdm(total=total, bar_format="{desc} |{bar:20}| {percentage:3.0f}%{postfix}", leave=False, dynamic_ncols=True, disable=None)


class TimeLeft:
    # The time left in the run, from whole epochs: the mean of the finished ones, training and evaluation both, times the
    # epochs to go, counted down from the start of this one. It falls steadily, where a rate taken from the bar's steps would
    # jump up at every evaluation, which pauses the bar. Until an epoch has finished, training's pace alone is all there is.
    def __init__(self, epochs):
        self.epochs, self.finished = epochs, []

    def start_epoch(self, epoch):
        self.epoch, self.started = epoch, time.monotonic()

    def end_epoch(self):
        self.finished.append(time.monotonic() - self.started)

    def __call__(self, fraction):
        # fraction: how much of this epoch's training is done.
        elapsed, epochs_left = time.monotonic() - self.started, self.epochs - self.epoch + 1
        per_epoch = sum(self.finished) / len(self.finished) if self.finished else elapsed / fraction
        return tqdm.format_interval(max(0.0, per_epoch * epochs_left - elapsed))


def batch_losses(model, data, batch, training=False):
    # The loss of each pair of the setup on one batch, keyed by pair_name; in training augmented, by the trained encoders.
    pairs = model.setup.pairs
    paired = dict.fromkeys(modality for pair in pairs for modality in (pair.first, pair.second))
    embeddings = {modality: model.embed(modality, data.inputs(modality, batch.indices(modality)), training) for modality in paired}
    return {pair_name(pair): contrastive(embeddings[pair.first], embeddings[pair.second], batch.owner(pair.first, pair.second, device), model.temperature(pair), pair) for pair in pairs}


def train_epoch(model, optimizer, scheduler, data, bar, time_left):
    setup = model.setup
    model.train()
    batches, total_loss = epoch_batches(setup, data), 0.0
    for step, batch in enumerate(batches, start=1):
        loss = sum(batch_losses(model, data, batch, training=True).values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if setup.clip_norm is not None:
            torch.nn.utils.clip_grad_norm_([p for group in optimizer.param_groups for p in group["params"]], setup.clip_norm)
        optimizer.step()
        scheduler.step()
        for temperature in model.temperatures.values():
            temperature.clamp_()
        model.update_average()
        total_loss += loss.item()
        bar.set_postfix_str(f"loss {total_loss / step:.3f}, {time_left(step / len(batches))} left", refresh=False)
        bar.update()
    return total_loss / len(batches)


@torch.no_grad()
def pair_losses(model, data, batches):
    # The training loss of each pair, keyed by pair_name, on these batches, by the evaluated encoders without augmentation;
    # NaN when there is no full batch.
    was_training = model.training
    model.eval()
    totals = {pair_name(pair): 0.0 for pair in model.setup.pairs}
    for batch in batches:
        for name, loss in batch_losses(model, data, batch).items():
            totals[name] += loss.item()
    model.train(was_training)
    return {name: total / len(batches) if batches else float("nan") for name, total in totals.items()}


def fixed_batches(setup, data, image_count=None):
    # The same batches every time, so a loss on them moves with the model only; training's random state is left as it was.
    state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        random.seed(SEED)
        batches = epoch_batches(setup, data, image_count)
    random.setstate(state)
    return batches


def evaluate_run(model, val_data, train_data):
    # What evaluation.csv holds: every search of the setup on val, and on the first train_eval_images train images when set,
    # each with the loss of the pair it is trained as (without augmentation, on that split's images); {split: {search: {metric: value}}}.
    setup = model.setup
    splits = {"val": (val_data, None)}
    if setup.train_eval_images:
        splits[f"train ({setup.train_eval_images:,} images)"] = (train_data, setup.train_eval_images)
    results = {}
    for split, (data, image_count) in splits.items():
        results[split] = evaluate(model, data, image_count)
        losses = pair_losses(model, data, fixed_batches(setup, data, image_count)) if setup.pairs else {}
        for pair in setup.pairs:
            # The search the pair trains, first -> second; a pair no search covers gets a row of its own.
            results[split].setdefault(search_name((pair.first, pair.second)), {})["loss"] = losses[pair_name(pair)]
    return results


def selection_score(setup, results):
    # The first search's select metric, turned so that higher is better.
    return better(setup.select, results[search_name(setup.evaluate[0])][setup.select])


def describe_score(setup, score):
    return f"{search_name(setup.evaluate[0])} {setup.select} {formatted(setup.select, better(setup.select, score))}"


def scores(setup, results):
    # The select metric of each search, the first picking the best model; every metric is in training_metrics.csv and the curves.
    return f"{setup.select} " + ", ".join(f"{name} {formatted(setup.select, metrics[setup.select])}" for name, metrics in results.items())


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


def train(setup, name, on_epoch=None):
    # Returns the best selection score (higher is better). on_epoch(epoch, score), if given, is called after each epoch
    # and may raise to stop the run, as core.training.tuning does to prune a trial that falls behind.
    torch.manual_seed(SEED)
    random.seed(SEED)
    run = Run(setup, name)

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
        # Nothing to train: the encoders are only evaluated as they start, on val and on train like a trained run's epochs.
        results = evaluate_run(model, val_data, train_data)
        print(f"\nwrote {run.write_evaluation(results)}")
        search = Search(val_data, embed(model, val_data, setup.evaluate[0]), *setup.evaluate[0])
        plot_confusion(search.confusion(), [*CLASS_NAMES, "OTHER"], run.ready(run.folder / "val_confusion_matrix.png"), f"val {search_name(setup.evaluate[0])}: classes of the top-{PRECISION_K} results, frozen encoders")
        print(f"nothing to train in {name}: search with it straight away, e.g. python3 -m scripts.search speech")
        return selection_score(setup, results["val"])

    steps_per_epoch = len(epoch_batches(setup, train_data))
    val_batches = fixed_batches(setup, val_data)
    optimizer, scheduler = build_optimizer(model, steps_per_epoch)

    # An interrupted run picks up from the checkpoint saved after its last finished epoch.
    resumed = run.resume(model, optimizer, scheduler)
    if resumed:
        start_epoch, best_score, best_epoch = resumed
        print(f"resuming from {run.checkpoint_file} at epoch {start_epoch} (best {describe_score(setup, best_score)})", flush=True)
    else:
        start_epoch, best_score, best_epoch = 1, None, 0
        run.write_config(model)
        if any(spec.start for spec in setup.encoders.values()):
            print(f"before training | {scores(setup, evaluate(model, val_data, per_epoch=True))}", flush=True)

    time_left = TimeLeft(setup.epochs)
    with progress_bar((setup.epochs - start_epoch + 1) * steps_per_epoch) as bar:
        for epoch in range(start_epoch, setup.epochs + 1):
            # Checked before training, so a resumed run that had already run out of patience stops straight away.
            if setup.patience is not None and epoch - 1 - best_epoch >= setup.patience:
                tqdm.write(f"stopping: no new best model for {setup.patience} epochs (best {describe_score(setup, best_score)} at epoch {best_epoch})")
                break
            bar.set_description_str(f"epoch {epoch}/{setup.epochs} train", refresh=False)
            time_left.start_epoch(epoch)
            epoch_start, learning_rate = time.monotonic(), scheduler.get_last_lr()[0]
            train_loss = train_epoch(model, optimizer, scheduler, train_data, bar, time_left)
            bar.set_description_str(f"epoch {epoch}/{setup.epochs} eval ")
            val_loss = sum(pair_losses(model, val_data, val_batches).values())
            results = evaluate(model, val_data, per_epoch=True)
            train_results = evaluate(model, train_data, setup.train_eval_images, per_epoch=True) if setup.train_eval_images else None
            seconds = time.monotonic() - epoch_start
            temperatures = {pair: temperature().item() for pair, temperature in model.temperatures.items()}
            run.log(epoch, seconds, learning_rate, train_loss, val_loss, temperatures, results, train_results)
            plot_run(run)

            score = selection_score(setup, results)
            new_best = best_score is None or score > best_score
            if new_best:
                best_score, best_epoch = score, epoch
                run.save_best(model, epoch, results)
            tqdm.write(f"epoch {epoch}/{setup.epochs} | {seconds // 60:.0f}m {seconds % 60:02.0f}s | loss train {train_loss:.3f} val {val_loss:.3f} | {scores(setup, results)}" + (" | new best" if new_best else ""))
            run.save_checkpoint(model, optimizer, scheduler, epoch, best_score, best_epoch)
            time_left.end_epoch()
            if on_epoch is not None:
                on_epoch(epoch, score)

    # Confusion matrix of the first search, by the saved best model.
    run.load_best(model)
    output_image = run.folder / "val_confusion_matrix.png"
    search = Search(val_data, embed(model, val_data, setup.evaluate[0]), *setup.evaluate[0])
    plot_confusion(search.confusion(), [*CLASS_NAMES, "OTHER"], output_image, f"val {search_name(setup.evaluate[0])}: classes of the top-{PRECISION_K} results, best model (epoch {best_epoch})")
    run.write_evaluation(evaluate_run(model, val_data, train_data))
    print(f"\nBest epoch {best_epoch}: {describe_score(setup, best_score)}, saved to {run.model_file}; curves, confusion matrix and evaluation.csv in {run.folder}/")
    return best_score
