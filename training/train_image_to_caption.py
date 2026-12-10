import argparse
import math
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

# Allow direct execution from the repository root: python3 training/train_image_to_caption.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from data_processing.caption_data import CaptionSplit, augment, centre_crop
from common import TEMPERATURE, TRAIN_CLASSES, create_run_directory, get_device
from models.caption_text_encoder import PCA_FILE
from models.image_cnn import ImageEncoderCNN

EPOCHS = 24
BATCH_SIZE = 256
LEARNING_RATE = 0.001
MIN_LEARNING_RATE = 0.00001
RECALL_KS = (1, 5, 10)
torch.manual_seed(53)
random.seed(53)
device = get_device()


def caption_to_image_loss(image_embeddings, caption_embeddings, targets):
    scores = caption_embeddings @ image_embeddings.T / TEMPERATURE
    return F.cross_entropy(scores, targets)


def caption_to_image_bce_loss(image_embeddings, caption_embeddings, targets):
    scores = caption_embeddings @ image_embeddings.T / TEMPERATURE
    pair_targets = torch.zeros_like(scores)
    pair_targets.scatter_(1, targets[:, None], 1.0)
    return F.binary_cross_entropy_with_logits(scores, pair_targets)


def train_epoch(image_encoder, optimizer, data):
    image_encoder.train()
    total_loss = 0.0
    total_captions = 0
    for image_indices in torch.randperm(len(data.images)).split(BATCH_SIZE):
        caption_indices = []
        target_image_positions = []
        for image_position, image_index in enumerate(image_indices.tolist()):
            image_caption_indices = data.image_captions[image_index]
            caption_indices.extend(image_caption_indices)
            target_image_positions.extend([image_position] * len(image_caption_indices))

        images = augment(data.images[image_indices]).to(device)
        image_embeddings = image_encoder(images)
        caption_embeddings = data.captions[caption_indices].to(device)
        targets = torch.tensor(target_image_positions, dtype=torch.long, device=device)
        loss = caption_to_image_loss(image_embeddings, caption_embeddings, targets)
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
def evaluate(image_encoder, data):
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
    return metrics, recalls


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


def main(resume_dir=None):
    run_directory = create_run_directory(TRAIN_CLASSES) if resume_dir is None else Path(resume_dir)
    output_file = run_directory / "model.pt"
    checkpoint_file = run_directory / "checkpoint.pt"
    print(f"Results directory: {run_directory}", flush=True)
    pca = torch.load(PCA_FILE, map_location="cpu")
    checkpoint = None
    if resume_dir is not None:
        checkpoint = load_checkpoint(checkpoint_file, pca)
        if checkpoint is None:
            raise SystemExit(f"No training checkpoint found at {checkpoint_file}")

    print("Loading images...", flush=True)
    train_data = CaptionSplit("train", class_names=TRAIN_CLASSES)
    val_data = CaptionSplit("val", class_names=TRAIN_CLASSES)
    image_encoder = ImageEncoderCNN().to(device)
    optimizer = torch.optim.Adam(image_encoder.parameters(), lr=LEARNING_RATE)
    print(f"classes: {', '.join(TRAIN_CLASSES) if TRAIN_CLASSES else 'all'} | train images: {len(train_data.images):,} | val images: {len(val_data.images):,}", flush=True)
    start_epoch, best_recall = resume_training(checkpoint, output_file, image_encoder, optimizer, val_data)

    for epoch in range(start_epoch, EPOCHS + 1):
        progress = (epoch - 1) / max(EPOCHS - 1, 1)
        cosine_weight = (1 + math.cos(math.pi * progress)) / 2
        learning_rate = MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * cosine_weight
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        train_loss = train_epoch(image_encoder, optimizer, train_data)
        metrics, recalls = evaluate(image_encoder, val_data)
        recall_at_10 = recalls[RECALL_KS.index(10)]
        recall_text = "/".join(f"{value:.1f}" for value in recalls)
        print(
            f"epoch {epoch} | lr {learning_rate:.2e} | loss {train_loss:.3f} | "
            f"val text->image R@1/5/10 (%) {recall_text}",
            flush=True,
        )
        for name, (matched, mismatched) in metrics.items():
            mismatch_text = "n/a" if mismatched is None else f"{mismatched:.4f}"
            print(f"  {name.replace('_', ' ')} | matched {matched:.4f} | mismatched {mismatch_text}", flush=True)
        model = {"image_encoder": image_encoder.state_dict(), "caption_pca": pca}
        if recall_at_10 > best_recall:
            best_recall = recall_at_10
            save_checkpoint(model, output_file)
            print(f"saved best model to {output_file} (R@10 {best_recall:.2f}%)", flush=True)
        latest = dict(model, optimizer=optimizer.state_dict(), epoch=epoch, best_recall=best_recall)
        save_checkpoint(latest, checkpoint_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the image-to-caption CNN.")
    parser.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue an existing run from its checkpoint.")
    main(parser.parse_args().resume)
