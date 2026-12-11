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
from core.runs.report import CLASS_NAMES, better, describe, formatted, print_table
from core.training.model import Model, device, pair_name
from core.runs.plots import plot_confusion, plot_run
from core.runs.run import Run


class TrainingDisplay:
    # What training shows in the terminal: a progress bar for the epoch, and the results written above it.
    def __init__(self, epochs, start_epoch, steps_per_epoch):
        self.epochs = epochs
        self.epoch = start_epoch
        self.first_epoch = start_epoch
        self.started = time.monotonic()
        # disable=None hides the bar when the output goes to a file, which leaves just the results.
        self.bar = tqdm(total=steps_per_epoch, desc=f"epoch {start_epoch}/{epochs} train", bar_format="{desc} |{bar:20}| {percentage:3.0f}%{postfix}", leave=False, dynamic_ncols=True, disable=None if steps_per_epoch else True)

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.bar.close()

    def write(self, text):
        tqdm.write(text)

    def start_epoch(self, epoch):
        self.epoch = epoch
        # The label changes before the reset redraws the bar, so the old one never shows at 0%.
        self.set_stage("train", refresh=False)
        self.bar.reset()

    def set_stage(self, stage, refresh=True):
        self.bar.set_description_str(f"epoch {self.epoch}/{self.epochs} {stage:<5}", refresh=refresh)

    def batch_done(self, loss):
        status = f"loss {loss:.3f}"
        finished = self.epoch - self.first_epoch
        # The time left is known once one epoch of this session has finished.
        if finished:
            seconds_per_epoch = (time.monotonic() - self.started) / (finished + self.bar.n / self.bar.total)
            seconds_left = seconds_per_epoch * (self.epochs - self.epoch + 1 - self.bar.n / self.bar.total)
            status += f", {seconds_left / 60:.0f} min left"
        self.bar.set_postfix_str(status, refresh=False)
        self.bar.update()


def train_epoch(model, optimizer, scheduler, scaler, data, display):
    setup = model.setup
    model.train()
    paired = list(dict.fromkeys(modality for pair in setup.pairs for modality in (pair.first, pair.second)))
    batches, total_loss = epoch_batches(setup, data), 0.0
    for step, batch in enumerate(batches, start=1):
        embeddings = {modality: model.embed(modality, data.inputs(modality, batch.indices(modality)), training=True) for modality in paired}
        loss = sum(contrastive(embeddings[pair.first], embeddings[pair.second], batch.owner(pair.first, pair.second, device), model.temperature(pair), pair.symmetric, pair.cosine_weight) for pair in setup.pairs)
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


@torch.no_grad()
def pair_losses(model, data, batches):
    # The training loss of each pair, keyed by pair_name, on these batches, by the evaluated encoders without augmentation;
    # NaN when there is no full batch.
    setup, was_training = model.setup, model.training
    model.eval()
    paired = list(dict.fromkeys(modality for pair in setup.pairs for modality in (pair.first, pair.second)))
    totals = {pair_name(pair): 0.0 for pair in setup.pairs}
    for batch in batches:
        embeddings = {modality: model.embed(modality, data.inputs(modality, batch.indices(modality))) for modality in paired}
        for pair in setup.pairs:
            totals[pair_name(pair)] += contrastive(embeddings[pair.first], embeddings[pair.second], batch.owner(pair.first, pair.second, device), model.temperature(pair), pair.symmetric, pair.cosine_weight).item()
    model.train(was_training)
    return {name: total / len(batches) if batches else float("nan") for name, total in totals.items()}


def validation_loss(model, data, batches):
    # The training loss, all pairs added, on val batches without augmentation.
    return sum(pair_losses(model, data, batches).values())


def fixed_batches(setup, data, image_count=None):
    # The same batches every time, so a loss on them moves with the model only; training's random state is left as it was.
    state = random.getstate()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(setup.seed)
        random.seed(setup.seed)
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


def print_results(display, setup, results, train_results=None):
    width = max(len(search_name(search)) for search in setup.evaluate)
    for name, metrics in results.items():
        train = f" | train {setup.select} {formatted(setup.select, train_results[name][setup.select])}" if train_results else ""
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


def train(setup, name, on_epoch=None):
    # Returns the best selection score (higher is better). on_epoch(epoch, score), if given, is called after each epoch
    # and may raise to stop the run, as scripts.tune does to prune a trial that falls behind.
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
        # Nothing to train: the encoders are only evaluated as they start, on val and on train like a trained run's epochs.
        results = evaluate_run(model, val_data, train_data)
        print_table(results)
        print(f"\nwrote {run.write_evaluation(results)}")
        print(f"nothing to train in {name}: search with it straight away, e.g. python3 -m scripts.search speech")
        return selection_score(setup, results["val"])

    if setup.ema_decay is not None:
        model.keep_average(setup.ema_decay)
    steps_per_epoch = len(epoch_batches(setup, train_data))
    val_batches = fixed_batches(setup, val_data)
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
                print_results(display, setup, evaluate(model, val_data, per_epoch=True))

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
            val_loss = validation_loss(model, val_data, val_batches)
            results = evaluate(model, val_data, per_epoch=True)
            train_results = evaluate(model, train_data, setup.train_eval_images, per_epoch=True) if setup.train_eval_images else None
            seconds = time.monotonic() - epoch_start
            temperatures = {pair: temperature().item() for pair, temperature in model.temperatures.items()}
            run.log(epoch, seconds, learning_rate, train_loss, temperatures, results, train_results, val_loss)
            plot_run(run)

            display.write(f"epoch {epoch}/{setup.epochs} | {seconds:.0f}s | lr {learning_rate:.2e} | loss train {train_loss:.3f} val {val_loss:.3f}" + "".join(f" | temperature {pair} {value:.4f}" for pair, value in temperatures.items()))
            print_results(display, setup, results, train_results)
            score = selection_score(setup, results)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                run.save_best(model, epoch, results)
                display.write(f"saved best model to {run.model_file} ({describe_score(setup, best_score)})")
            run.save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_score, best_epoch)
            if on_epoch is not None:
                on_epoch(epoch, score)

    # Confusion matrix of the first search, by the saved best model.
    run.load_best(model)
    output_image = run.folder / "val_confusion_matrix.png"
    search = Search(val_data, embed(model, val_data, setup.evaluate[0]), *setup.evaluate[0])
    plot_confusion(search.confusion(), [*CLASS_NAMES, "OTHER"], output_image, f"val {search_name(setup.evaluate[0])}: classes of the top-{PRECISION_K} results, best model (epoch {best_epoch})")
    results = evaluate_run(model, val_data, train_data)
    print()
    print_table(results)
    run.write_evaluation(results)
    print(f"\nBest epoch {best_epoch}: {describe_score(setup, best_score)}, saved to {run.model_file}; curves, confusion matrix and evaluation.csv in {run.folder}/")
    return best_score
