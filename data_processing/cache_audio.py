import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# Allow direct execution from the repository root: python3 data_processing/cache_audio.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile
import torch
from common import HOP_LENGTH, MAX_FRAMES, N_MELS, SAMPLE_RATE, SPLITS, print_progress
from data_processing.audio_data import log_mel
from data_processing.layout import METADATA, Layout, require

LAYOUT = Layout()


def frame_count(path):
    # Frames the clip will have, read from the wav header.
    return min(MAX_FRAMES, soundfile.info(path).frames // HOP_LENGTH + 1)


def load_clip(path):
    # The log-mel frames of one wav file.
    samples, rate = soundfile.read(path, dtype="float32")
    if rate != SAMPLE_RATE or samples.ndim != 1:
        raise SystemExit(f"{path} is not {SAMPLE_RATE} Hz mono.")
    return log_mel(torch.from_numpy(samples)).numpy()


def cache_split(split, pool):
    # Row i of the metadata is clip i; all clips go end to end in one array, with the start of each saved beside it.
    require(METADATA, LAYOUT.metadata(split))
    with open(LAYOUT.metadata(split), newline="") as file:
        paths = [LAYOUT.wav(split, row["audio_filename"]) for row in csv.DictReader(file)]
    offsets = np.concatenate([[0], np.cumsum(pool.map(frame_count, paths, chunksize=256))])
    mels_file, offsets_file = LAYOUT.audio(split)
    mels = np.lib.format.open_memmap(mels_file, mode="w+", dtype=np.float16, shape=(int(offsets[-1]), N_MELS))
    start_time = time.monotonic()
    for index, clip in enumerate(pool.imap(load_clip, paths, chunksize=32)):
        mels[offsets[index]:offsets[index + 1]] = clip
        if (index + 1) % 500 == 0 or index + 1 == len(paths):
            print_progress(f"{split} clips", index + 1, len(paths), start_time)
    print()
    mels.flush()
    np.save(offsets_file, offsets)
    print(f"{split}: {len(paths):,} clips, {offsets[-1]:,} frames saved to {mels_file}")


def main():
    # Caches every split with one worker per core.
    LAYOUT.features.mkdir(parents=True, exist_ok=True)
    with Pool(initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for split in SPLITS:
            cache_split(split, pool)


if __name__ == "__main__":
    main()
