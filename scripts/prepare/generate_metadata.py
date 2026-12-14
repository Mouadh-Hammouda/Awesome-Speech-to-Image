import csv
import json
from pathlib import Path

from core.dataset import layout
from core.dataset.layout import DOWNLOAD, SPLITS, require



def read_captions(split):
    # Same (image_id, caption_number) naming as scripts/prepare/download_raw_dataset.py.
    require(DOWNLOAD, layout.spoken_coco(split))
    with open(layout.spoken_coco(split)) as file:
        image_entries = json.load(file)["data"]
    return {
        f"{Path(image_entry['image']).stem[-12:]}_{caption_number}": caption["text"]
        for image_entry in image_entries
        for caption_number, caption in enumerate(image_entry["captions"])
    }


def write_metadata(split):
    captions = read_captions(split)
    # Same sorted wav order as extract_sense_features.py, so row i matches row i of {split}_x.npy.
    wav_files = sorted(layout.raw_folder(split).glob("*.wav"))
    with open(layout.metadata(split), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "audio_filename", "image_id", "caption"])
        for row, wav_file in enumerate(wav_files):
            writer.writerow([row, wav_file.name, wav_file.stem.rsplit("_", 1)[0], captions[wav_file.stem]])


def main():
    for split in SPLITS:
        write_metadata(split)
