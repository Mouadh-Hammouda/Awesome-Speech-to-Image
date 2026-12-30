"""Shared encoder loading and image embeddings for search and diagnostics."""

import torch

from data_processing.caption_data import centre_crop, load_images
from common import RAW_DIR, get_device, model_file
from models.caption_text_encoder import CaptionTextEncoder
from models.image_cnn import ImageEncoderCNN

BATCH_SIZE = 128

device = get_device()


def load_image_encoder(class_names=None, *, trained_file=None):
    trained_file = trained_file or model_file(class_names)
    checkpoint = torch.load(trained_file, map_location="cpu")
    image_encoder = ImageEncoderCNN(checkpoint.get("num_blocks", 7), dropout=checkpoint.get("dropout", 0.0)).to(device)
    weights = checkpoint["image_encoder"]
    projection = image_encoder.layers[-1]
    projection_key = f"layers.{len(image_encoder.layers) - 1}.weight"
    weight = weights[projection_key]
    if weight.shape[1] == 4 * projection.in_features:
        # Older models projected four copies of each pooled channel.
        weights[projection_key] = weight.reshape(projection.out_features, projection.in_features, 4).sum(dim=-1)
    image_encoder.load_state_dict(weights)
    return image_encoder.eval(), checkpoint["caption_pca"]


def load_encoders(class_names=None, *, trained_file=None):
    image_encoder, pca = load_image_encoder(class_names, trained_file=trained_file)
    return image_encoder, CaptionTextEncoder(pca, device)


@torch.no_grad()
def embed_split(image_encoder, split, class_names=None, *, trained_file=None):
    trained_file = trained_file or model_file(class_names)
    embeddings_file = trained_file.parent / f"{split}_image_embeddings.pt"
    # Saved embeddings are out of date once the model has been retrained.
    if embeddings_file.exists() and embeddings_file.stat().st_mtime > trained_file.stat().st_mtime:
        saved = torch.load(embeddings_file, map_location=device)
        image_ids, image_embeddings = saved["image_ids"], saved["image_embeddings"]
    else:
        image_ids = sorted(image_file.stem for image_file in (RAW_DIR / split).glob("*.jpg"))
        images = load_images(split, image_ids)
        image_embeddings = torch.cat([image_encoder(centre_crop(batch).to(device)) for batch in images.split(BATCH_SIZE)])
        torch.save({"image_ids": image_ids, "image_embeddings": image_embeddings.cpu()}, embeddings_file)
    return [RAW_DIR / split / f"{image_id}.jpg" for image_id in image_ids], image_embeddings
