import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # must be set before torch is imported

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

# Allow direct execution from the repository root: python3 training/train_plain_cnn.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from common import CLASSES, EMBEDDING_SIZE, RESULTS_DIR, get_device
from data_processing.augment import MIN_CROP_AREA, augment, resize
from data_processing.caption_data import CaptionSplit
from models.plain_cnn import ImageEncoderCNN, load_plain
from tools.image.plot_training import plot_confusion, plot_runs
from training.console import TrainingDisplay
from training.metrics import class_confusion, retrieval_metrics

# Input side in pixels (images are cached at 224).
IMAGE_SIZE = 128
# Saves GPU memory but is slower; needed for 224 px on a 4 GB GPU.
CHECKPOINT_BLOCKS = False
EPOCHS = 80
WARMUP_EPOCHS = 2
# Images per batch, each with all its captions.
BATCH_SIZE = 256
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1.0
EMA_DECAY = 0.99
INITIAL_TEMPERATURE = 0.07
MIN_TEMPERATURE = 0.01
TRAIN_EVAL_IMAGES = 2000

torch.manual_seed(53)
device = get_device()


def caption_to_image_loss(image_embeddings, captions, caption_images, logit_scale):
    # Cross-entropy: each caption (a row of scores) must pick its own image out of the batch's images.
    return F.cross_entropy(logit_scale.exp() * captions @ image_embeddings.T, caption_images)


def train_epoch(image_encoder, ema_model, logit_scale, optimizer, scheduler, scaler, data, display):
    # One pass over the images in random full batches; returns the mean loss.
    image_encoder.train()
    batches = torch.randperm(len(data)).split(BATCH_SIZE)[:len(data) // BATCH_SIZE]
    total_loss = 0.0
    for step, images in enumerate(batches, start=1):
        batch_images = augment(data.load_images(images).to(device, non_blocking=True), image_encoder.image_size)
        captions, caption_images = data.batch_captions(images)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            image_embeddings = image_encoder(batch_images)
        loss = caption_to_image_loss(image_embeddings.float(), captions.to(device), caption_images.to(device), logit_scale)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema_model.update_parameters(image_encoder)
        with torch.no_grad():
            logit_scale.clamp_(max=math.log(1 / MIN_TEMPERATURE))
        total_loss += loss.item()
        display.batch_done(total_loss / step)
    return total_loss / len(batches)


@torch.no_grad()
def embed_images(image_encoder, data, image_count):
    # Each image is embedded together with its mirror image.
    image_encoder.eval()
    embeddings = []
    for indices in torch.arange(image_count).split(BATCH_SIZE):
        batch = resize(data.load_images(indices).to(device), image_encoder.image_size)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            embedding = image_encoder(batch).float() + image_encoder(batch.flip(-1)).float()
        embeddings.append(F.normalize(embedding, dim=-1))
    return torch.cat(embeddings)


@torch.no_grad()
def evaluate(image_encoder, data, logit_scale, image_count=None):
    # Retrieval metrics and the unaugmented loss on the first image_count images (all by default).
    image_count = image_count or len(data)
    rows = (data.caption_images < image_count).nonzero().squeeze(1)
    captions, caption_images = data.captions[rows].to(device), data.caption_images[rows].to(device)
    image_embeddings = embed_images(image_encoder, data, image_count)
    metrics = retrieval_metrics(captions, image_embeddings, caption_images, data.image_classes[:image_count].to(device), list(CLASSES))
    losses = []
    for start in range(0, image_count - BATCH_SIZE + 1, BATCH_SIZE):
        batch = ((caption_images >= start) & (caption_images < start + BATCH_SIZE)).nonzero().squeeze(1)
        losses.append(caption_to_image_loss(image_embeddings[start:start + BATCH_SIZE], captions[batch], caption_images[batch] - start, logit_scale).item())
    metrics["loss"] = sum(losses) / len(losses)
    return metrics


def write_run_config(folder, config, best=None):
    # run_config.json: what the run was, and its best val result so far.
    content = {"run": folder.name, **config}
    if best:
        content["best val"] = {"epoch": best["epoch"], **{key: round(best[key], 2) for key in ("t2i R@1", "t2i R@5", "t2i R@10", "i2t R@1", "t2i MRR")}}
    (folder / "run_config.json").write_text(json.dumps(content, indent=2) + "\n")


def log_metrics(log_file, row):
    # Appends one epoch to the CSV.
    is_new = not log_file.exists()
    with open(log_file, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if is_new:
            writer.writeheader()
        writer.writerow({key: value if isinstance(value, int) else float(f"{value:.6g}") for key, value in row.items()})


def main():
    # Trains or resumes a run; the best epoch by val t2i R@1 is saved as model.pt.
    parser = argparse.ArgumentParser(description="Train the plain image CNN into the caption space.")
    parser.add_argument("--name", help=f"train into {RESULTS_DIR}_<name>/ instead of {RESULTS_DIR}/")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="training length")
    options = parser.parse_args()
    folder = RESULTS_DIR.with_name(f"{RESULTS_DIR.name}_{options.name}") if options.name else RESULTS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    model_file, checkpoint_file = folder / "model.pt", folder / "checkpoint.pt"

    print("Loading data...", end="\r", flush=True)
    train_data, val_data = CaptionSplit("train"), CaptionSplit("val")

    image_encoder = ImageEncoderCNN(IMAGE_SIZE)
    image_encoder.checkpoint_blocks = CHECKPOINT_BLOCKS
    image_encoder = image_encoder.to(device).to(memory_format=torch.channels_last)
    ema_model = AveragedModel(image_encoder, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY), use_buffers=True)
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / INITIAL_TEMPERATURE), device=device))
    # Weight decay on the weight matrices only.
    optimizer = torch.optim.AdamW([
        {"params": [p for p in image_encoder.parameters() if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
        {"params": [p for p in image_encoder.parameters() if p.ndim < 2], "weight_decay": 0.0},
        {"params": [logit_scale], "weight_decay": 0.0},
    ], lr=LEARNING_RATE)
    # Linear warmup, then a cosine curve down to zero, stepped once per batch.
    steps_per_epoch = len(train_data) // BATCH_SIZE
    warmup, total = WARMUP_EPOCHS * steps_per_epoch, options.epochs * steps_per_epoch
    factor = lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    config = {
        "architecture": image_encoder.architecture(),
        "training": {
            "loss": "caption -> image (one-sided)",
            "epochs": options.epochs,
            "batch": f"{BATCH_SIZE} images with all their captions",
            "learning rate": LEARNING_RATE,
            "warmup epochs": WARMUP_EPOCHS,
            "weight decay": WEIGHT_DECAY,
            "EMA decay": EMA_DECAY,
            "augmentation": f"random crop (min area {MIN_CROP_AREA}), flip, colour jitter, grayscale, random erasing",
        },
        "checkpoint blocks": CHECKPOINT_BLOCKS,
        "caption space": f"BGE-M3 1024-d, centred, PCA to {EMBEDDING_SIZE}-d (frozen)",
    }

    best_recall, start_epoch = -1.0, 1
    if checkpoint_file.exists():
        checkpoint = torch.load(checkpoint_file, map_location=device)
        saved = checkpoint.get("settings", {})
        if any(saved.get("training", {}).get(key) != value for key, value in config["training"].items()) or saved["architecture"]["input"] != config["architecture"]["input"]:
            raise SystemExit(f"{checkpoint_file} was trained with other settings; use the same ones to resume, or another --name.")
        image_encoder.load_state_dict(checkpoint["model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        logit_scale.data.fill_(checkpoint["logit_scale"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        best_recall, start_epoch = checkpoint["best_recall"], checkpoint["epoch"] + 1
    else:
        write_run_config(folder, config)

    print(f"Training the plain CNN: {len(train_data):,} train images, {len(val_data):,} val images, {config['architecture']['parameters']:,} parameters, on {device}")
    print(f"input {IMAGE_SIZE} px, channels {config['architecture']['channels']}, epochs {options.epochs}, folder {folder}/")
    with TrainingDisplay(options.epochs, start_epoch, steps_per_epoch) as display:
        for epoch in range(start_epoch, options.epochs + 1):
            display.start_epoch(epoch)
            epoch_start = time.monotonic()
            train_loss = train_epoch(image_encoder, ema_model, logit_scale, optimizer, scheduler, scaler, train_data, display)
            display.set_stage("eval")
            val = evaluate(ema_model.module, val_data, logit_scale)
            train = evaluate(ema_model.module, train_data, logit_scale, TRAIN_EVAL_IMAGES)
            seconds = time.monotonic() - epoch_start
            log_metrics(folder / "training_metrics.csv", {"epoch": epoch, "seconds": seconds, "lr": scheduler.get_last_lr()[0], "loss": train_loss, "temperature": 1 / logit_scale.exp().item(), "train eval loss": train["loss"], "train t2i R@1": train["t2i R@1"], "train t2i R@10": train["t2i R@10"], **{f"val {name}": value for name, value in val.items()}})
            plot_runs([folder], folder / "training_curves.png")
            is_best = val["t2i R@1"] > best_recall
            if is_best:
                best_recall = val["t2i R@1"]
                torch.save({"model": ema_model.module.state_dict(), "arch": "plain", "image_size": IMAGE_SIZE, "settings": config, "metrics": {"epoch": epoch, **val}}, model_file)
                write_run_config(folder, config, {"epoch": epoch, **val})
            # Saved every epoch, so an interrupted run picks up where it left off.
            torch.save({"model": image_encoder.state_dict(), "arch": "plain", "image_size": IMAGE_SIZE, "settings": config, "ema_model": ema_model.state_dict(), "logit_scale": logit_scale.item(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch, "best_recall": best_recall}, checkpoint_file)
            display.epoch_done(seconds, train_loss, train, val, is_best)

    # Confusion matrix of the saved best model.
    saved = torch.load(model_file, map_location=device)
    best_model, best = load_plain(saved).to(device).to(memory_format=torch.channels_last), saved["metrics"]
    class_names = [*CLASSES, "OTHER"]
    matrix = class_confusion(val_data.captions.to(device), embed_images(best_model, val_data, len(val_data)), val_data.caption_images.to(device), val_data.image_main_classes.to(device), len(class_names))
    plot_confusion(matrix, class_names, folder / "val_confusion_matrix.png", f"val: classes of each caption's top-10 images, best model (epoch {best['epoch']}, t2i R@1 {best['t2i R@1']:.1f})")
    print(f"\nBest epoch {best['epoch']}: val t2i R@1 / R@5 / R@10 = {best['t2i R@1']:.1f} / {best['t2i R@5']:.1f} / {best['t2i R@10']:.1f}, saved to {model_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue from the last saved epoch.")
        raise SystemExit(130)
