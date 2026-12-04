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
LEARNING_RATE = 1e-3
OBJECT_LOSS_WEIGHT = 0.05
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


def recall(scores, is_match):
    hits = is_match.gather(1, scores.topk(max(RECALL_KS), dim=1).indices)
    return [100.0 * hits[:, :k].any(dim=1).float().mean().item() for k in RECALL_KS]


@torch.no_grad()
def evaluate(image_encoder, data):
    image_encoder.eval()
    image_embeddings = torch.cat([image_encoder(centre_crop(images).to(device)) for images in data.images.split(BATCH_SIZE)])
    caption_embeddings = data.captions.to(device)
    is_match = data.caption_images.to(device)[:, None] == torch.arange(len(image_embeddings), device=device)
    # A hit if the caption's own image is among its top-k closest images.
    scores = caption_embeddings @ image_embeddings.T
    return recall(scores, is_match)


def main():
    if OBJECT_ANNOTATIONS is not None and not OBJECT_ANNOTATIONS.is_file():
        raise FileNotFoundError(f"COCO instance annotations not found: {OBJECT_ANNOTATIONS}")
    output_file = model_file(TRAIN_CLASSES)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_file = output_file.with_name("checkpoint.pt")
    checkpoint = torch.load(checkpoint_file, map_location="cpu") if checkpoint_file.exists() else None
    pca = torch.load(PCA_FILE, map_location="cpu")
    if checkpoint is not None and any(not torch.equal(value, checkpoint["caption_pca"][key]) for key, value in pca.items()):
        raise ValueError("The saved caption vectors use a different PCA basis from the CNN checkpoint.")

    print("Loading images...", flush=True)
    train_data = CaptionSplit("train", class_names=TRAIN_CLASSES)
    val_data = CaptionSplit("val", class_names=TRAIN_CLASSES)
    image_encoder = ImageEncoderCNN().to(device)
    parameters = list(image_encoder.parameters())
    object_head = None
    object_targets = None
    if OBJECT_ANNOTATIONS is not None:
        object_targets, category_ids = load_object_targets(OBJECT_ANNOTATIONS, train_data.image_ids)
        object_head = torch.nn.Linear(EMBEDDING_SIZE, len(category_ids)).to(device)
        parameters.extend(object_head.parameters())
        print(f"object checklist: {len(category_ids)} categories | loss weight: {OBJECT_LOSS_WEIGHT}", flush=True)
    optimizer = torch.optim.Adam(parameters, lr=LEARNING_RATE)
    # Decays the learning rate from LEARNING_RATE towards zero along a cosine curve, stepped once per epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    print(f"classes: {', '.join(TRAIN_CLASSES) if TRAIN_CLASSES else 'all'} | train images: {len(train_data.images):,} | val images: {len(val_data.images):,}", flush=True)
    best_recall = -1.0
    start_epoch = 1
    if checkpoint is not None:
        image_encoder.load_state_dict(checkpoint["image_encoder"])
        if object_head is not None:
            if checkpoint.get("object_category_ids") != category_ids:
                raise ValueError("The COCO categories differ from the checkpoint. Use a fresh results directory.")
            object_head.load_state_dict(checkpoint["object_head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        best_recall = checkpoint["best_recall"]
        start_epoch = checkpoint["epoch"] + 1
        print(f"resuming from {checkpoint_file} at epoch {start_epoch} (best R@10 {best_recall:.1f})", flush=True)

    for epoch in range(start_epoch, EPOCHS + 1):
        learning_rate = scheduler.get_last_lr()[0]
        train_loss = train_epoch(image_encoder, optimizer, train_data, object_head, object_targets)
        scheduler.step()
        recalls = evaluate(image_encoder, val_data)
        print(f"epoch {epoch} | lr {learning_rate:.2e} | loss {train_loss:.3f} | text->image R@1/5/10 " + "/".join(f"{value:.1f}" for value in recalls), flush=True)
        model = {"image_encoder": image_encoder.state_dict(), "caption_pca": pca}
        if recalls[-1] > best_recall:
            best_recall = recalls[-1]
            torch.save(model, output_file)
            print(f"saved best model to {output_file} (R@10 {best_recall:.1f})", flush=True)
        latest = {**model, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                  "epoch": epoch, "best_recall": best_recall}
        if object_head is not None:
            latest.update(object_head=object_head.state_dict(), object_category_ids=category_ids)
        torch.save(latest, checkpoint_file)


if __name__ == "__main__":
    main()
