import csv
import numpy as np
import random
import torch
from PIL import Image, ImageOps
from common import (
    CLASSES,
    DATA_DIR,
    IMAGE_SIZE,
    LOAD_SIZE,
    RAW_DIR,
)
from models.caption_text_encoder import caption_embeddings_file


def class_of(words):
    # The first class whose words appear, else len(CLASSES) for none.
    return next((index for index, class_words in enumerate(CLASSES.values()) if words & class_words), len(CLASSES))


def read_caption_rows(split):
    with (DATA_DIR / f"{split}_meta.csv").open(newline="") as file:
        return list(csv.DictReader(file))


def load_caption_embeddings(split, rows):
    vectors = np.load(caption_embeddings_file(split), mmap_mode="r")
    # Filtering keeps the original CSV row numbers.
    indices = [int(row["row"]) for row in rows]
    return torch.from_numpy(vectors[indices])


def load_images(split, image_ids):
    if not len(image_ids):
        raise ValueError(f"No images to load for {split}.")
    images = np.empty((len(image_ids), LOAD_SIZE, LOAD_SIZE, 3), dtype=np.uint8)
    for index, image_id in enumerate(image_ids):
        with Image.open(RAW_DIR / split / f"{image_id}.jpg") as image:
            images[index] = ImageOps.pad(
                image.convert("RGB"),
                (LOAD_SIZE, LOAD_SIZE),
                color=(128, 128, 128),
            )
    return torch.from_numpy(images).permute(0, 3, 1, 2)

def keep_images_of_classes(rows, class_names):
    # An image is kept, with all its captions, if any of its captions mentions one of the classes.
    class_words = set().union(*(CLASSES[name] for name in class_names))
    kept_image_ids = {row["image_id"] for row in rows if class_words & set(row["caption"].split())}
    return [row for row in rows if row["image_id"] in kept_image_ids]


class CaptionSplit:
    # class_names restricts the split to images of those CLASSES; None keeps every image.
    def __init__(self, split, class_names=None):
        rows = read_caption_rows(split)
        if class_names is not None:
            rows = keep_images_of_classes(rows, class_names)
        self.captions = load_caption_embeddings(split, rows)
        row_image_ids = [row["image_id"] for row in rows]
        self.image_ids = sorted(set(row_image_ids))
        image_index = {image_id: index for index, image_id in enumerate(self.image_ids)}
        self.caption_images = torch.tensor([image_index[image_id] for image_id in row_image_ids])
        self.image_captions = [[] for _ in self.image_ids]
        for row, image in enumerate(self.caption_images.tolist()):
            self.image_captions[image].append(row)
        self.images = load_images(split, self.image_ids)


def crop(images, top, left):
    return images[:, :, top:top + IMAGE_SIZE, left:left + IMAGE_SIZE]


def augment(images, generator=None):
    images = crop(images, random.randint(0, LOAD_SIZE - IMAGE_SIZE), random.randint(0, LOAD_SIZE - IMAGE_SIZE))
    return torch.where(torch.rand(len(images), 1, 1, 1, generator=generator) < 0.5, images.flip(3), images)


def centre_crop(images):
    margin = (LOAD_SIZE - IMAGE_SIZE) // 2
    return crop(images, margin, margin)
