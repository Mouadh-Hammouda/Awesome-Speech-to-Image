import csv

import numpy as np
import torch
import torch.nn.functional as F
from common import DATA_DIR, FEATURES_DIR, N_MELS, RAW_DIR, audio_files, caption_file
from data_processing.caption_data import image_classes

# Random speed change of up to this share in training.
SPEED = 0.1
# SpecAugment: number and width of the blanked bands.
FREQUENCY_MASKS, FREQUENCY_WIDTH = 2, 12
TIME_MASKS, TIME_WIDTH = 2, 40


class AudioSplit:
    # The cached clips of a split with the caption vector of what each says; the captions are only training targets.
    def __init__(self, split):
        mels_file, offsets_file = audio_files(split)
        for file in (FEATURES_DIR / f"{split}_image_ids.txt", mels_file, offsets_file, caption_file(split)):
            if not file.exists():
                raise SystemExit(f"{file} is missing: run the data steps in README.md first (cache_images, cache_audio, extract_caption_features, reduce_caption_features).")
        image_ids = (FEATURES_DIR / f"{split}_image_ids.txt").read_text().split()
        image_index = {image_id: index for index, image_id in enumerate(image_ids)}
        with open(DATA_DIR / f"{split}_meta.csv", newline="") as file:
            rows = list(csv.DictReader(file))
        self.caption_images = torch.tensor([image_index[row["image_id"]] for row in rows])
        self.captions = torch.from_numpy(np.load(caption_file(split))).float()
        # What each clip says, the photo it describes (only shown by the tools), and the classes of that photo, from its captions' words.
        self.texts = [row["caption"].capitalize() for row in rows]
        self.image_files = [RAW_DIR / split / f"{image_id}.jpg" for image_id in image_ids]
        self.image_classes, self.image_main_classes = image_classes(rows, self.caption_images, len(image_ids))
        self.mels = np.load(mels_file, mmap_mode="r")
        self.offsets = np.load(offsets_file)
        if len(self.offsets) - 1 != len(rows):
            raise SystemExit(f"{mels_file} does not match {split}_meta.csv: run cache_audio.py again.")

    def __len__(self):
        return len(self.captions)

    def clips(self, rows, speed=0.0):
        # (frames, N_MELS) tensors of the given rows; with speed > 0 each is stretched in time by a random factor.
        clips = []
        for row in rows.tolist():
            clip = torch.from_numpy(np.array(self.mels[self.offsets[row]:self.offsets[row + 1]]))
            if speed:
                length = max(8, round(len(clip) / np.random.uniform(1 - speed, 1 + speed)))
                clip = F.interpolate(clip.T[None].float(), size=length, mode="linear", align_corners=False)[0].T.half()
            clips.append(clip)
        return clips


def pad(clips):
    # (batch, N_MELS, longest) with zeros after each clip's end, and the clips' lengths.
    lengths = torch.tensor([len(clip) for clip in clips])
    mels = torch.zeros(len(clips), N_MELS, int(lengths.max()), dtype=torch.float16)
    for index, clip in enumerate(clips):
        mels[index, :, :len(clip)] = clip.T
    return mels, lengths


def random_bands(size, extents, count, max_width):
    # (batch, size) booleans with `count` random bands per row, each inside that row's first `extents` positions.
    batch, device = len(extents), extents.device
    positions = torch.arange(size, device=device)[None]
    bands = torch.zeros(batch, size, dtype=torch.bool, device=device)
    limit = (extents // 5).clamp(max=max_width)
    for _ in range(count):
        width = (torch.rand(batch, device=device) * (limit + 1)).long()
        start = (torch.rand(batch, device=device) * (extents - width)).long()
        bands |= (positions >= start[:, None]) & (positions < (start + width)[:, None])
    return bands


def spec_augment(mels, lengths):
    # Blanks random frequency and time bands of a padded batch with each clip's mean.
    mels = mels.float()
    steps = mels.shape[-1]
    valid = torch.arange(steps, device=mels.device)[None] < lengths[:, None]
    mean = (mels * valid[:, None]).sum(dim=(1, 2)) / (lengths * N_MELS)
    frequency = random_bands(N_MELS, torch.full_like(lengths, N_MELS), FREQUENCY_MASKS, FREQUENCY_WIDTH)
    time = random_bands(steps, lengths, TIME_MASKS, TIME_WIDTH)
    return torch.where(frequency[:, :, None] | time[:, None, :], mean[:, None, None], mels)
