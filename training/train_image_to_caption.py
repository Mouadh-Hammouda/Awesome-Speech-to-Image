import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

# Allow direct execution from the repository root: python3 training/train_image_to_caption.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from data_processing.caption_data import CaptionSplit, augment, centre_crop
from common import EMBEDDING_SIZE, IMAGE_SIZE, LOAD_SIZE, TEMPERATURE, TRAIN_CLASSES, create_run_directory, get_device
from models.caption_text_encoder import PCA_FILE
from models.image_cnn import ImageEncoderCNN

EPOCHS = 24
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MIN_LEARNING_RATE = 0.00001
RECALL_KS = (1, 5, 10)
LOSS_COLUMNS = ("epoch", "train_loss", "val_loss", "train_gallery_loss")
SEED = 53
torch.manual_seed(SEED)
random.seed(SEED)
device = get_device()


def caption_to_image_loss(image_embeddings, caption_embeddings, targets, temperature=TEMPERATURE):
    scores = caption_embeddings @ image_embeddings.T / temperature
    return F.cross_entropy(scores, targets)


def caption_to_image_bce_loss(image_embeddings, caption_embeddings, targets):
    scores = caption_embeddings @ image_embeddings.T / TEMPERATURE
    pair_targets = torch.zeros_like(scores)
    pair_targets.scatter_(1, targets[:, None], 1.0)
    return F.binary_cross_entropy_with_logits(scores, pair_targets)


def train_epoch(image_encoder, optimizer, data, temperature=TEMPERATURE, data_generator=None):
    image_encoder.train()
    total_loss = 0.0
    total_captions = 0
    for image_indices in torch.randperm(len(data.images), generator=data_generator).split(BATCH_SIZE):
        caption_indices = []
        target_image_positions = []
        for image_position, image_index in enumerate(image_indices.tolist()):
            image_caption_indices = data.image_captions[image_index]
            caption_indices.extend(image_caption_indices)
            target_image_positions.extend([image_position] * len(image_caption_indices))

        images = augment(data.images[image_indices], generator=data_generator).to(device)
        image_embeddings = image_encoder(images)
        caption_embeddings = data.captions[caption_indices].to(device)
        targets = torch.tensor(target_image_positions, dtype=torch.long, device=device)
        loss = caption_to_image_loss(image_embeddings, caption_embeddings, targets, temperature)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        caption_count = len(caption_indices)
        total_loss += loss.item() * caption_count
        total_captions += caption_count
    return total_loss / total_captions


def mean_mismatched_manhattan(caption_embeddings, image_embeddings, targets):
    # Use the CPU for L1 cdist on MPS. Batch the pairs to keep memory bounded.
    if image_embeddings.device.type == "mps":
        caption_embeddings = caption_embeddings.cpu()
        image_embeddings = image_embeddings.cpu()
        targets = targets.cpu()
    total = image_embeddings.new_zeros(())
    for captions, source_images in zip(caption_embeddings.split(BATCH_SIZE), targets.split(BATCH_SIZE)):
        distances = torch.cdist(captions, image_embeddings, p=1)
        distances.scatter_(1, source_images[:, None], 0.0)
        total += distances.sum()
    return total.item() / (len(targets) * (len(image_embeddings) - 1))


@torch.no_grad()
def evaluate(image_encoder, data, *, with_loss=False, temperature=TEMPERATURE):
    image_encoder.eval()
    image_embeddings = torch.cat([image_encoder(centre_crop(images).to(device)) for images in data.images.split(BATCH_SIZE)])
    caption_embeddings = data.captions.to(device)
    targets = data.caption_images.to(device)
    matched_images = image_embeddings[targets]
    similarity = F.cosine_similarity(caption_embeddings, matched_images, dim=1).clamp(-1.0, 1.0)
    matched_similarity = similarity.mean().item()
    matched_distance = (1.0 - similarity).mean().item()
    matched_manhattan = (caption_embeddings - matched_images).abs().sum(dim=1).mean().item()

    scores = caption_embeddings @ image_embeddings.T
    top_images = scores.topk(min(max(RECALL_KS), len(image_embeddings)), dim=1).indices
    hits = top_images == targets[:, None]
    recalls = [100.0 * hits[:, :k].any(dim=1).float().mean().item() for k in RECALL_KS]

    wrong_similarity = wrong_distance = wrong_manhattan = None
    wrong_pairs = scores.numel() - len(targets)
    if wrong_pairs:
        matched_scores = scores.gather(1, targets[:, None])
        mean_wrong_score = (scores.sum() - matched_scores.sum()) / wrong_pairs
        wrong_similarity = mean_wrong_score.clamp(-1.0, 1.0).item()
        wrong_distance = 1.0 - wrong_similarity
        wrong_manhattan = mean_mismatched_manhattan(caption_embeddings, image_embeddings, targets)

    metrics = {
        "cosine_similarity": (matched_similarity, wrong_similarity),
        "cosine_distance": (matched_distance, wrong_distance),
        "manhattan_distance": (matched_manhattan, wrong_manhattan),
    }
    if with_loss:
        # Chunk the captions to avoid another full gallery-sized score matrix.
        loss_sum = sum(
            F.cross_entropy(batch_scores / temperature, batch_targets, reduction="sum")
            for batch_scores, batch_targets in zip(scores.split(BATCH_SIZE), targets.split(BATCH_SIZE))
        )
        return metrics, recalls, loss_sum.item() / len(targets)
    return metrics, recalls


def training_gallery(data, size):
    # Match the validation gallery size without ranking all training images.
    images = sorted(random.Random(SEED).sample(range(len(data.images)), min(size, len(data.images))))
    captions = [row for image in images for row in data.image_captions[image]]
    targets = [i for i, image in enumerate(images) for _ in data.image_captions[image]]
    return SimpleNamespace(
        images=data.images[images],
        captions=data.captions[captions],
        caption_images=torch.tensor(targets),
    )


def metric_columns(split, metrics, recalls):
    row = {f"{split}_recall_at_{k}": value for k, value in zip(RECALL_KS, recalls)}
    for metric, (matched, mismatched) in metrics.items():
        row[f"{split}_{metric}_matched"] = matched
        row[f"{split}_{metric}_mismatched"] = mismatched
    return row


def loss_rows(history):
    return [dict(zip(LOSS_COLUMNS, row)) for row in history]


def save_csv(path, rows, columns):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_run_config(run_directory, image_encoder, train_data, val_data, train_eval, start_epoch, num_blocks,
                    temperature=TEMPERATURE, seed=SEED):
    config = {
        "start_epoch": start_epoch,
        "num_blocks": num_blocks,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": seed,
        "device": str(device),
        "train_classes": TRAIN_CLASSES,
        "train_images": len(train_data.images),
        "train_captions": len(train_data.captions),
        "train_gallery_images": len(train_eval.images),
        "train_gallery_captions": len(train_eval.captions),
        "val_images": len(val_data.images),
        "val_captions": len(val_data.captions),
        "load_size": LOAD_SIZE,
        "image_size": IMAGE_SIZE,
        "embedding_size": EMBEDDING_SIZE,
        "caption_pca_file": str(PCA_FILE),
        "temperature": temperature,
        "dropout": image_encoder.dropout.p,
        "loss": "caption-to-image cross-entropy",
        "optimizer": "Adam",
        "learning_rate_schedule": "cosine decay",
        "learning_rate": LEARNING_RATE,
        "min_learning_rate": MIN_LEARNING_RATE,
        "model_architecture": str(image_encoder),
        "trainable_parameters": sum(parameter.numel() for parameter in image_encoder.parameters() if parameter.requires_grad),
    }
    (run_directory / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")


def save_metric_plots(run_directory, history):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    save_csv(run_directory / "metric_history.csv", history, history[-1])
    epochs = [row["epoch"] for row in history]
    recall_figure = Figure(figsize=(10, 4), layout="constrained")
    distance_figure = Figure(figsize=(10, 4), layout="constrained")
    recall_axes = recall_figure.subplots(1, len(RECALL_KS), sharey=True)
    distance_axes = distance_figure.subplots(1, 3)
    for k, ax in zip(RECALL_KS, recall_axes):
        ax.set(title=f"Recall@{k}", ylim=(0, 100))
        for split, label in (("train", "Training sample"), ("val", "Validation")):
            ax.plot(epochs, [row[f"{split}_recall_at_{k}"] for row in history], ".-", label=label)
    recall_axes[0].set_ylabel("Recall (%)")

    for metric, ax in zip(("cosine_similarity", "cosine_distance", "manhattan_distance"), distance_axes):
        ax.set_title(metric.replace("_", " ").capitalize())
        for split, label, color in (("train", "Train", "C0"), ("val", "Validation", "C1")):
            for pair, style in (("matched", ".-"), ("mismatched", ".--")):
                ax.plot(epochs, [row[f"{split}_{metric}_{pair}"] for row in history],
                        style, color=color, label=f"{label} {pair}")

    for axes in (recall_axes, distance_axes):
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.25)
        axes[-1].legend()
    recall_figure.savefig(run_directory / "recall_curves.png", dpi=300)
    distance_figure.savefig(run_directory / "embedding_metric_curves.png", dpi=300)


def save_loss_plot(run_directory, history):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    rows = loss_rows(history)
    save_csv(run_directory / "loss_history.csv", rows, LOSS_COLUMNS)
    epochs = [row["epoch"] for row in rows]
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    axes = figure.subplots()
    for column, label in (("train_loss", "Training loss (in-batch)"),
                          ("train_gallery_loss", "Training loss (evaluation gallery)"),
                          ("val_loss", "Validation loss (full gallery)")):
        axes.plot(epochs, [row.get(column) for row in rows], ".-", label=label)
    axes.set(title="Training and validation loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.legend()
    figure.savefig(run_directory / "loss_curves.png", dpi=300)


def load_checkpoint(checkpoint_file, pca):
    if not checkpoint_file.exists():
        return None

    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    if any(not torch.equal(value, checkpoint["caption_pca"][key]) for key, value in pca.items()):
        raise ValueError("The saved caption vectors use a different PCA basis from the CNN checkpoint.")
    return checkpoint


def save_checkpoint(checkpoint, path):
    # Publish the file only after torch.save finishes, so readers see a complete checkpoint.
    temporary_file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            torch.save(checkpoint, temporary_file)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def resume_training(checkpoint, output_file, image_encoder, optimizer, val_data):
    if checkpoint is None:
        return 1, -1.0

    best_recall = checkpoint.get("best_recall")
    if best_recall is None:
        # A distance-selected checkpoint needs an R@10 score for its best export.
        best_model = load_checkpoint(output_file, checkpoint["caption_pca"])
        best_recall = -1.0
        if best_model is not None:
            image_encoder.load_state_dict(best_model["image_encoder"])
            _, recalls = evaluate(image_encoder, val_data)
            best_recall = recalls[RECALL_KS.index(10)]

    image_encoder.load_state_dict(checkpoint["image_encoder"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    start_epoch = checkpoint["epoch"] + 1
    print(f"resuming at epoch {start_epoch} | best R@10 {best_recall:.2f}%", flush=True)
    return start_epoch, best_recall


def main(resume_dir=None, *, num_blocks=7, run_directory=None, temperature=TEMPERATURE, dropout=0.0, seed=SEED):
    run_directory = Path(resume_dir) if resume_dir is not None else (run_directory or create_run_directory(TRAIN_CLASSES))
    output_file = run_directory / "model.pt"
    checkpoint_file = run_directory / "checkpoint.pt"
    print(f"Results directory: {run_directory}", flush=True)
    pca = torch.load(PCA_FILE, map_location="cpu")
    checkpoint = None
    if resume_dir is not None:
        checkpoint = load_checkpoint(checkpoint_file, pca)
        if checkpoint is None:
            raise SystemExit(f"No training checkpoint found at {checkpoint_file}")
        num_blocks = checkpoint.get("num_blocks", 7)
        temperature = checkpoint.get("temperature", TEMPERATURE)
        dropout = checkpoint.get("dropout", 0.0)
        seed = checkpoint.get("seed", SEED)

    torch.manual_seed(seed)
    random.seed(seed)
    print("Loading images...", flush=True)
    train_data = CaptionSplit("train", class_names=TRAIN_CLASSES)
    val_data = CaptionSplit("val", class_names=TRAIN_CLASSES)
    train_eval = training_gallery(train_data, len(val_data.images))
    image_encoder = ImageEncoderCNN(num_blocks, dropout=dropout).to(device)
    # Preserve the original shuffle sequence while keeping dropout draws independent.
    data_generator = torch.Generator().set_state(torch.get_rng_state())
    if checkpoint is not None and "data_rng_state" in checkpoint:
        data_generator.set_state(checkpoint["data_rng_state"])
        random.setstate(checkpoint["crop_rng_state"])
    optimizer = torch.optim.Adam(image_encoder.parameters(), lr=LEARNING_RATE)
    print(f"classes: {', '.join(TRAIN_CLASSES) if TRAIN_CLASSES else 'all'} | train images: {len(train_data.images):,} | val images: {len(val_data.images):,}", flush=True)
    print(f"training recall gallery: {len(train_eval.images):,} images, {len(train_eval.captions):,} captions", flush=True)
    start_epoch, best_recall = resume_training(checkpoint, output_file, image_encoder, optimizer, val_data)
    loss_history = [] if checkpoint is None else checkpoint.get("loss_history", [])
    metric_history = [] if checkpoint is None else checkpoint.get("metric_history", [])
    total_epoch_seconds = sum(row.get("epoch_seconds", 0.0) for row in metric_history)
    save_run_config(run_directory, image_encoder, train_data, val_data, train_eval, start_epoch, num_blocks,
                    temperature, seed)

    for epoch in range(start_epoch, EPOCHS + 1):
        progress = (epoch - 1) / max(EPOCHS - 1, 1)
        cosine_weight = (1 + math.cos(math.pi * progress)) / 2
        learning_rate = MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * cosine_weight
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        start_time = time.perf_counter()
        train_loss = train_epoch(image_encoder, optimizer, train_data, temperature, data_generator)
        train_end = time.perf_counter()
        train_metrics, train_recalls, train_gallery_loss = evaluate(
            image_encoder, train_eval, with_loss=True, temperature=temperature
        )
        train_eval_end = time.perf_counter()
        metrics, recalls, val_loss = evaluate(image_encoder, val_data, with_loss=True, temperature=temperature)
        val_end = time.perf_counter()
        epoch_seconds = val_end - start_time
        total_epoch_seconds += epoch_seconds
        loss_history.append((epoch, train_loss, val_loss, train_gallery_loss))
        metric_history.append(dict(epoch=epoch, **metric_columns("train", train_metrics, train_recalls),
                                   **metric_columns("val", metrics, recalls), learning_rate=learning_rate,
                                   train_seconds=train_end - start_time, train_eval_seconds=train_eval_end - train_end,
                                   val_seconds=val_end - train_eval_end, epoch_seconds=epoch_seconds,
                                   cumulative_measured_seconds=total_epoch_seconds))
        recall_at_10 = recalls[RECALL_KS.index(10)]
        recall_text = "/".join(f"{value:.1f}" for value in recalls)
        train_recall_text = "/".join(f"{value:.1f}" for value in train_recalls)
        print(
            f"epoch {epoch} | lr {learning_rate:.2e} | train loss {train_loss:.3f} | train gallery loss {train_gallery_loss:.3f} | val loss {val_loss:.3f} | "
            f"text->image R@1/5/10 (%) train {train_recall_text} | val {recall_text} | {epoch_seconds:.1f}s",
            flush=True,
        )
        for name, (matched, mismatched) in metrics.items():
            mismatch_text = "n/a" if mismatched is None else f"{mismatched:.4f}"
            print(f"  {name.replace('_', ' ')} | matched {matched:.4f} | mismatched {mismatch_text}", flush=True)
        model = {"image_encoder": image_encoder.state_dict(), "caption_pca": pca, "num_blocks": num_blocks,
                 "dropout": dropout}
        if recall_at_10 > best_recall:
            best_recall = recall_at_10
            save_checkpoint(model, output_file)
            print(f"saved best model to {output_file} (R@10 {best_recall:.2f}%)", flush=True)
        latest = dict(model, seed=seed, data_rng_state=data_generator.get_state(), crop_rng_state=random.getstate(),
                      temperature=temperature, optimizer=optimizer.state_dict(), epoch=epoch, best_recall=best_recall,
                      loss_history=loss_history, metric_history=metric_history)
        save_checkpoint(latest, checkpoint_file)
        save_csv(run_directory / "loss_history.csv", loss_rows(loss_history), LOSS_COLUMNS)
        save_csv(run_directory / "metric_history.csv", metric_history, metric_history[-1])

    if loss_history:
        save_loss_plot(run_directory, loss_history)
    if metric_history:
        save_metric_plots(run_directory, metric_history)
    return best_recall


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the image-to-caption CNN.")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue an existing run from its checkpoint.")
    parser.add_argument("--num-blocks", type=int, choices=(4, 5, 6, 7), default=7)
    args = parser.parse_args()
    main(args.resume, num_blocks=args.num_blocks)
