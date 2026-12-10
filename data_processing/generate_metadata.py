import csv
import json
import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 data_processing/generate_metadata.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import SPLITS
from data_processing.layout import DOWNLOAD, Layout, require

LAYOUT = Layout()


def read_captions(split):
    # Same (image_id, caption_number) naming as data_processing/download_raw_dataset.py.
    require(DOWNLOAD, LAYOUT.spoken_coco(split))
    with open(LAYOUT.spoken_coco(split)) as file:
        image_entries = json.load(file)["data"]
    return {
        f"{Path(image_entry['image']).stem[-12:]}_{caption_number}": caption["text"]
        for image_entry in image_entries
        for caption_number, caption in enumerate(image_entry["captions"])
    }


def write_metadata(split):
    captions = read_captions(split)
    # Same sorted wav order as extract_sense_features.py, so row i matches row i of {split}_x.npy.
    wav_files = sorted(LAYOUT.raw_folder(split).glob("*.wav"))
    with open(LAYOUT.metadata(split), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "audio_filename", "image_id", "caption"])
        for row, wav_file in enumerate(wav_files):
            writer.writerow([row, wav_file.name, wav_file.stem.rsplit("_", 1)[0], captions[wav_file.stem]])


def main():
    for split in SPLITS:
        write_metadata(split)


if __name__ == "__main__":
    main()
