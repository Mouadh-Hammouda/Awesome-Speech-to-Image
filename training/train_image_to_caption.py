import random
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 training/train_image_to_caption.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from data_processing.caption_data import CaptionSplit, augment, centre_crop, load_object_targets
from common import EMBEDDING_SIZE, OBJECT_ANNOTATIONS, TEMPERATURE, TRAIN_CLASSES, get_device, model_file
from models.caption_text_encoder import PCA_FILE
from models.image_cnn import ImageEncoderCNN

EPOCHS = 60
BATCH_SIZE = 256
LEARNING_RATE = 1e-4
OBJECT_LOSS_WEIGHT = 0.4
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


def balanced_object_loss(object_logits, checklist):
    """Give present and absent objects equal weight in the batch."""
    errors = F.binary_cross_entropy_with_logits(object_logits, checklist, reduction="none")
    present = checklist.bool()
    absent = ~present
    present_error = errors[present].sum() / present.sum().clamp_min(1)
    absent_error = errors[absent].sum() / absent.sum().clamp_min(1)
    return 0.5 * (present_error + absent_error)


def train_epoch(image_encoder, optimizer, data, object_head=None, object_targets=None):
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
        if object_head is not None:
            object_logits = object_head(image_embeddings)
            checklist = object_targets[image_indices].to(device)
            object_loss = balanced_object_loss(object_logits, checklist)
            loss = loss + OBJECT_LOSS_WEIGHT * object_loss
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


def build_training_components(image_ids):
    models = {"image_encoder": ImageEncoderCNN().to(device)}
    object_targets = category_ids = None
    if OBJECT_ANNOTATIONS is not None:
        object_targets, category_ids = load_object_targets(OBJECT_ANNOTATIONS, image_ids)
        models["object_head"] = torch.nn.Linear(EMBEDDING_SIZE, len(category_ids)).to(device)
        print(f"object checklist: {len(category_ids)} categories | loss weight: {OBJECT_LOSS_WEIGHT}", flush=True)

    parameters = [parameter for model in models.values() for parameter in model.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    return dict(models, optimizer=optimizer, scheduler=scheduler), object_targets, category_ids


def resume_training(checkpoint, output_file, components, category_ids, val_data):
    if checkpoint is None:
        return 1, float("inf")
    if category_ids is not None and checkpoint.get("object_category_ids") != category_ids:
        raise ValueError("The COCO categories differ from the checkpoint. Use a fresh results directory.")

    best_distance = checkpoint.get("best_cosine_distance", float("inf"))
    if "best_cosine_distance" not in checkpoint:
        # Older checkpoints tracked recall. Score their exported best model before restoring the latest state.
        best_model = load_checkpoint(output_file, checkpoint["caption_pca"])
        if best_model is not None:
            image_encoder = components["image_encoder"]
            image_encoder.load_state_dict(best_model["image_encoder"])
            metrics, _ = evaluate(image_encoder, val_data)
            best_distance, _ = metrics["cosine_distance"]

    for name, component in components.items():
        component.load_state_dict(checkpoint[name])
    start_epoch = checkpoint["epoch"] + 1
    print(f"resuming at epoch {start_epoch} | best cosine distance {best_distance:.4f}", flush=True)
    return start_epoch, best_distance


def main():
    if OBJECT_ANNOTATIONS is not None and not OBJECT_ANNOTATIONS.is_file():
        raise FileNotFoundError(f"COCO instance annotations not found: {OBJECT_ANNOTATIONS}")
    output_file = model_file(TRAIN_CLASSES)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_file.with_name("checkpoint.pt")
    pca = torch.load(PCA_FILE, map_location="cpu")
    checkpoint = load_checkpoint(checkpoint_file, pca)

    print("Loading images...", flush=True)
    train_data = CaptionSplit("train", class_names=TRAIN_CLASSES)
    val_data = CaptionSplit("val", class_names=TRAIN_CLASSES)
    components, object_targets, category_ids = build_training_components(train_data.image_ids)
    print(f"classes: {', '.join(TRAIN_CLASSES) if TRAIN_CLASSES else 'all'} | train images: {len(train_data.images):,} | val images: {len(val_data.images):,}", flush=True)
    start_epoch, best_distance = resume_training(checkpoint, output_file, components, category_ids, val_data)

    image_encoder = components["image_encoder"]
    object_head = components.get("object_head")
    optimizer = components["optimizer"]
    scheduler = components["scheduler"]
    for epoch in range(start_epoch, EPOCHS + 1):
        learning_rate = scheduler.get_last_lr()[0]
        train_loss = train_epoch(image_encoder, optimizer, train_data, object_head, object_targets)
        scheduler.step()
        metrics, recalls = evaluate(image_encoder, val_data)
        distance, _ = metrics["cosine_distance"]
        recall_text = "/".join(f"{value:.1f}" for value in recalls)
        print(
            f"epoch {epoch} | lr {learning_rate:.2e} | loss {train_loss:.3f} | "
            f"val text->image R@1/5/10 (%) {recall_text}",
            flush=True,
        )
        for name, (matched, mismatched) in metrics.items():
            mismatch_text = "n/a" if mismatched is None else f"{mismatched:.4f}"
            print(f"  {name.replace('_', ' ')} | matched {matched:.4f} | mismatched {mismatch_text}", flush=True)
        latest = {name: component.state_dict() for name, component in components.items()}
        if distance < best_distance:
            best_distance = distance
            model = {"image_encoder": latest["image_encoder"], "caption_pca": pca}
            torch.save(model, output_file)
            print(f"saved best model to {output_file} (cosine distance {best_distance:.4f})", flush=True)
        latest.update(caption_pca=pca, epoch=epoch, best_cosine_distance=best_distance)
        if object_head is not None:
            latest["object_category_ids"] = category_ids
        torch.save(latest, checkpoint_file)


if __name__ == "__main__":
    main()
