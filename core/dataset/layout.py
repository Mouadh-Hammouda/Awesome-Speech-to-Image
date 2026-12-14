"""Prepared data layout: the name of every file the data steps write and Split reads, under data/."""

from pathlib import Path

DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "features"
SPLITS = ["train", "val"]
# Images are cached larger than the CNN input, so random crops keep detail.
CACHE_SIZE = 224
# Size of the space shared by images, captions and speech: the caption vectors are reduced to it.
EMBEDDING_SIZE = 256

# The data steps, the modules of scripts/prepare/ in the order they run; each writes the files named after it below.
DOWNLOAD = "download_raw_dataset"
METADATA = "generate_metadata"
IMAGES = "cache_images"
CAPTIONS = "extract_caption_features"
REDUCED_CAPTIONS = "reduce_caption_features"
AUDIO = "cache_audio"


def command(step):
    return f"python3 -m scripts.prepare {step}"


def require(step, *files):
    # Stops with the step to run when a file it writes is missing.
    for file in files:
        if not file.exists():
            raise SystemExit(f"{file} is missing: run {command(step)} first.")


# DOWNLOAD: the SpokenCOCO captions, and every split's wav files and images.
def spoken_coco(split):
    return RAW_DIR / f"SpokenCOCO_{split}.json"


def raw_folder(split):
    return RAW_DIR / split


def image(split, image_id):
    return RAW_DIR / split / f"{image_id}.jpg"


def wav(split, audio_filename):
    return RAW_DIR / split / audio_filename


# METADATA: one row per spoken caption.
def metadata(split):
    return DATA_DIR / f"{split}_meta.csv"


# IMAGES: every image at CACHE_SIZE in one uint8 array, and the image id of each.
def image_ids(split):
    return FEATURES_DIR / f"{split}_image_ids.txt"


def images(split):
    return FEATURES_DIR / f"{split}_images_{CACHE_SIZE}.npy"


# CAPTIONS: the centred BGE-M3 vector of every row, and the train mean they were centred with.
def full_captions(split):
    return FEATURES_DIR / f"{split}_text.npy"


CAPTION_MEAN = FEATURES_DIR / "caption_mean.npy"


# REDUCED_CAPTIONS: the caption vectors reduced to EMBEDDING_SIZE, and the PCA that reduced them.
# The size is in the name, so these never mix with the full BGE-M3 vectors.
def captions(split):
    return FEATURES_DIR / f"{split}_text_{EMBEDDING_SIZE}.npy"


CAPTION_PCA = FEATURES_DIR / f"caption_pca_{EMBEDDING_SIZE}.npy"


# AUDIO: all frames of a split's clips end to end in one array, and where each clip starts in it.
def audio(split):
    return FEATURES_DIR / f"{split}_audio_mels.npy", FEATURES_DIR / f"{split}_audio_offsets.npy"


# The files each step writes; once all of them exist the step is done.
OUTPUTS = {
    DOWNLOAD: [spoken_coco(split) for split in SPLITS],
    METADATA: [metadata(split) for split in SPLITS],
    IMAGES: [file for split in SPLITS for file in (image_ids(split), images(split))],
    CAPTIONS: [*(full_captions(split) for split in SPLITS), CAPTION_MEAN],
    REDUCED_CAPTIONS: [*(captions(split) for split in SPLITS), CAPTION_PCA],
    AUDIO: [file for split in SPLITS for file in audio(split)],
}
