import csv
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

# Allow direct execution from the repository root: python3 data_processing/generate_metadata.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import DATA_DIR, RAW_DIR
from data_processing.download_raw_dataset import COCO_IMAGES_URL, IMAGE_DOWNLOAD_THREADS, download_image

TRAIN_IMAGES = 55_000


def read_captions(split):
    # Same (image_id, caption_number) naming as data_processing/download_raw_dataset.py.
    with open(RAW_DIR / f"SpokenCOCO_{split}.json") as file:
        image_entries = json.load(file)["data"]
    return {
        f"{Path(image_entry['image']).stem[-12:]}_{caption_number}": caption["text"]
        for image_entry in image_entries
        for caption_number, caption in enumerate(image_entry["captions"])
    }


def write_metadata(split):
    captions = read_captions(split)
    # Same sorted wav order as extract_sense_features.py, so row i matches row i of {split}_x.npy.
    wav_files = sorted((RAW_DIR / split).glob("*.wav"))
    with open(DATA_DIR / f"{split}_meta.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "audio_filename", "image_id", "caption"])
        for row, wav_file in enumerate(wav_files):
            writer.writerow([row, wav_file.name, wav_file.stem.rsplit("_", 1)[0], captions[wav_file.stem]])


def select_training_images():
    with (DATA_DIR / "val_meta.csv").open(newline="") as file:
        validation_ids = {row["image_id"] for row in csv.DictReader(file)}

    images = {}
    with (RAW_DIR / "SpokenCOCO_train.json").open() as file:
        for entry in json.load(file)["data"]:
            path = entry["image"]
            image_id = Path(path).stem[-12:]
            texts = (caption["text"].strip() for caption in entry["captions"])
            captions = list(dict.fromkeys(text for text in texts if text))
            if image_id not in validation_ids and len(captions) >= 2:
                images[image_id] = (path, captions[:2])

    if len(images) < TRAIN_IMAGES:
        raise ValueError(f"Need {TRAIN_IMAGES:,} training images with two captions. Found {len(images):,}.")

    # Keep the original WAV-backed photos in the selection across download retries.
    original_ids = {wav.stem.rsplit("_", 1)[0] for wav in (RAW_DIR / "train").glob("*.wav")}
    selected = sorted(original_ids & images.keys())[:TRAIN_IMAGES]
    selected += random.Random(53).sample(sorted(images.keys() - original_ids), TRAIN_IMAGES - len(selected))
    return {image_id: images[image_id] for image_id in sorted(selected)}


def download_training_images(images):
    folder = RAW_DIR / "train"
    folder.mkdir(parents=True, exist_ok=True)
    missing = [(image_id, path) for image_id, (path, _) in images.items() if not (folder / f"{image_id}.jpg").is_file()]
    print(f"Training photos: {len(images):,} selected, {len(missing):,} to download.", flush=True)
    if not missing:
        return

    with TemporaryDirectory(dir=folder) as temp, ThreadPoolExecutor(IMAGE_DOWNLOAD_THREADS) as executor:
        def download_one(item):
            image_id, path = item
            image = Path(temp) / f"{image_id}.jpg"
            download_image(f"{COCO_IMAGES_URL}/{path}", image)
            image.replace(folder / image.name)

        download_one(missing[0])
        for start in range(1, len(missing), 256):
            for _ in executor.map(download_one, missing[start:start + 256]):
                pass
            print(f"Downloaded {min(start + 256, len(missing)):,}/{len(missing):,} training JPEGs.", flush=True)


def main():
    if not (DATA_DIR / "val_meta.csv").exists():
        write_metadata("val")

    images = select_training_images()
    download_training_images(images)

    rows = ((image_id, caption) for image_id, (_, captions) in images.items() for caption in captions)
    with TemporaryDirectory(dir=DATA_DIR) as temp:
        metadata = Path(temp) / "train_meta.csv"
        with metadata.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["row", "image_id", "caption"])
            writer.writerows((row, image_id, caption) for row, (image_id, caption) in enumerate(rows))
        metadata.replace(DATA_DIR / "train_meta.csv")
    print(f"Wrote {2 * len(images):,} training captions to data/train_meta.csv.")


if __name__ == "__main__":
    try:
        main()
    except OSError as error:
        raise SystemExit(f"Could not prepare the dataset: {error}") from None
