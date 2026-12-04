import csv
import json
import math
import sys
import time
from pathlib import Path

# Allow direct execution from the repository root: python3 training/train_speech_to_caption.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from common import EMBEDDING_SIZE, print_progress, speech_model_file
from data_processing.audio_data import SPEED, AudioSplit, pad, spec_augment
from models.audio_cnn import AudioEncoderCNN
from retrieval.speech_retrieval import device, embed_clips
from tools.speech.plot_training import plot_speech_run
from training.metrics import ranking_metrics

EPOCHS = 40
WARMUP_EPOCHS = 2
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
INITIAL_TEMPERATURE = 0.07
MIN_TEMPERATURE = 0.01
TRAIN_EVAL_IMAGES = 2000

torch.manual_seed(53)


def speech_loss(audio, captions, caption_images, logit_scale):
    # Each clip picks its own caption among the batch's (other captions of its photo are ignored), plus the cosine distance to it.
    scores = logit_scale.exp() * audio @ captions.T
    rows = torch.arange(len(audio), device=audio.device)
    same_image = (caption_images[:, None] == caption_images[None]) & (rows[:, None] != rows[None])
    return F.cross_entropy(scores.masked_fill(same_image, float("-inf")), rows) + 1 - (audio * captions).sum(dim=1).mean()


def train_epoch(audio_encoder, logit_scale, optimizer, scheduler, data, epoch):
    # One pass over the clips in random full batches with speed change and SpecAugment; returns the mean loss.
    audio_encoder.train()
    steps = len(data) // BATCH_SIZE
    start_time, total_loss = time.monotonic(), 0.0
    for step, rows in enumerate(torch.randperm(len(data))[:steps * BATCH_SIZE].split(BATCH_SIZE), start=1):
        mels, lengths = pad(data.clips(rows, SPEED))
        lengths = lengths.to(device)
        mels = spec_augment(mels.to(device), lengths)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            audio = audio_encoder(mels, lengths).float()
        loss = speech_loss(audio, data.captions[rows].to(device), data.caption_images[rows].to(device), logit_scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        with torch.no_grad():
            logit_scale.clamp_(max=math.log(1 / MIN_TEMPERATURE))
        total_loss += loss.item()
        if step % 20 == 0:
            print_progress(f"epoch {epoch}", step, steps, start_time)
    return total_loss / steps


@torch.no_grad()
def evaluate(audio_encoder, data, logit_scale, image_count=None):
    # Speech -> caption metrics and the unaugmented loss for the clips of the first image_count images.
    rows = (data.caption_images < (image_count or len(data))).nonzero().squeeze(1)
    audio = embed_clips(audio_encoder, data.clips(rows))
    captions, caption_images = data.captions[rows].to(device), data.caption_images[rows].to(device)
    metrics = ranking_metrics(audio @ captions.T, torch.arange(len(rows), device=device))
    metrics["cos"] = (audio * captions).sum(dim=1).mean().item()
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(0)).to(device)
    batches = order[:len(rows) // BATCH_SIZE * BATCH_SIZE].split(BATCH_SIZE)
    metrics["loss"] = sum(speech_loss(audio[batch], captions[batch], caption_images[batch], logit_scale).item() for batch in batches) / len(batches)
    return metrics


def write_run_config(folder, config, best=None):
    # run_config.json: what the run was, and its best val result so far.
    content = {"run": folder.name, **config}
    if best:
        content["best val"] = {"epoch": best["epoch"], **{key: round(best[key], 3) for key in ("R@1", "R@5", "R@10", "MRR", "cos")}}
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
    # Trains or resumes the audio CNN; the best epoch by val speech -> caption R@1 is saved as model.pt.
    model_file = speech_model_file()
    folder, checkpoint_file = model_file.parent, model_file.with_name("checkpoint.pt")
    folder.mkdir(parents=True, exist_ok=True)

    print("Loading data...", end="\r", flush=True)
    train_data, val_data = AudioSplit("train"), AudioSplit("val")

    audio_encoder = AudioEncoderCNN().to(device)
    logit_scale = torch.nn.Parameter(torch.tensor(math.log(1 / INITIAL_TEMPERATURE), device=device))
    # Weight decay on the weight matrices only.
    optimizer = torch.optim.AdamW([
        {"params": [p for p in audio_encoder.parameters() if p.ndim >= 2], "weight_decay": WEIGHT_DECAY},
        {"params": [p for p in audio_encoder.parameters() if p.ndim < 2] + [logit_scale], "weight_decay": 0.0},
    ], lr=LEARNING_RATE)
    # Linear warmup, then a cosine curve down to zero, stepped once per batch.
    steps_per_epoch = len(train_data) // BATCH_SIZE
    warmup, total = WARMUP_EPOCHS * steps_per_epoch, EPOCHS * steps_per_epoch
    factor = lambda step: (step + 1) / warmup if step < warmup else 0.5 * (1 + math.cos(math.pi * (step - warmup) / (total - warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    config = {
        "architecture": audio_encoder.architecture(),
        "training": {
            "loss": "clip -> own caption cross-entropy + cosine distance",
            "epochs": EPOCHS,
            "batch": f"{BATCH_SIZE} clips",
            "learning rate": LEARNING_RATE,
            "warmup epochs": WARMUP_EPOCHS,
            "weight decay": WEIGHT_DECAY,
            "augmentation": f"speed change up to {SPEED}, SpecAugment",
        },
        "caption space": f"BGE-M3 1024-d, centred, PCA to {EMBEDDING_SIZE}-d (frozen)",
    }

    best_recall, start_epoch = -1.0, 1
    if checkpoint_file.exists():
        checkpoint = torch.load(checkpoint_file, map_location=device)
        audio_encoder.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        logit_scale.data.fill_(checkpoint["logit_scale"])
        best_recall, start_epoch = checkpoint["best_recall"], checkpoint["epoch"] + 1
    else:
        write_run_config(folder, config)

    print(f"Training the audio CNN: {len(train_data):,} train clips, {len(val_data):,} val clips, {config['architecture']['parameters']:,} parameters, on {device}")
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_start = time.monotonic()
        train_loss = train_epoch(audio_encoder, logit_scale, optimizer, scheduler, train_data, epoch)
        val = evaluate(audio_encoder, val_data, logit_scale)
        train = evaluate(audio_encoder, train_data, logit_scale, TRAIN_EVAL_IMAGES)
        seconds = time.monotonic() - epoch_start
        log_metrics(folder / "speech_metrics.csv", {"epoch": epoch, "seconds": seconds, "lr": scheduler.get_last_lr()[0], "loss": train_loss, "temperature": 1 / logit_scale.exp().item(), **{f"train {name}": value for name, value in train.items()}, **{f"val {name}": value for name, value in val.items()}})
        plot_speech_run(folder)
        print(f"epoch {epoch}/{EPOCHS} | {seconds:.0f}s | loss {train_loss:.3f} | val R@1/5/10 {val['R@1']:.1f}/{val['R@5']:.1f}/{val['R@10']:.1f} | train R@1 {train['R@1']:.1f} | cos {val['cos']:.3f}", flush=True)
        if val["R@1"] > best_recall:
            best_recall = val["R@1"]
            torch.save({"model": audio_encoder.state_dict(), "metrics": {"epoch": epoch, **val}}, model_file)
            write_run_config(folder, config, {"epoch": epoch, **val})
            print(f"saved best model to {model_file}", flush=True)
        # Saved every epoch, so an interrupted run picks up where it left off.
        torch.save({"model": audio_encoder.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "logit_scale": logit_scale.item(), "epoch": epoch, "best_recall": best_recall}, checkpoint_file)
    print(f"Best val speech -> caption R@1 {best_recall:.1f}, model in {model_file}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Run the same command again to continue from the last saved epoch.")
        raise SystemExit(130)
