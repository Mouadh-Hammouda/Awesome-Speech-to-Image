"""Prepared data layout: the name of every file the data steps write and Split reads, under one data root."""

from pathlib import Path

from common import CACHE_SIZE, DATA_DIR, EMBEDDING_SIZE

# The data steps, in the order README.md runs them; each writes the files named after it below.
DOWNLOAD = "download_raw_dataset"
METADATA = "generate_metadata"
IMAGES = "cache_images"
CAPTIONS = "extract_caption_features"
REDUCED_CAPTIONS = "reduce_caption_features"
AUDIO = "cache_audio"


def command(step):
    return f"python3 data_processing/{step}.py"


def require(step, *files):
    # Stops with the step to run when a file it writes is missing.
    for file in files:
        if not file.exists():
            raise SystemExit(f"{file} is missing: run {command(step)} first.")


class Layout:
    def __init__(self, root=DATA_DIR):
        self.root = Path(root)
        self.raw = self.root / "raw"
        self.features = self.root / "features"

    # DOWNLOAD: the SpokenCOCO captions, and every split's wav files and images.
    def spoken_coco(self, split):
        return self.raw / f"SpokenCOCO_{split}.json"

    def raw_folder(self, split):
        return self.raw / split

    def image(self, split, image_id):
        return self.raw / split / f"{image_id}.jpg"

    def wav(self, split, audio_filename):
        return self.raw / split / audio_filename

    # METADATA: one row per spoken caption.
    def metadata(self, split):
        return self.root / f"{split}_meta.csv"

    # IMAGES: every image at CACHE_SIZE in one uint8 array, and the image id of each.
    def image_ids(self, split):
        return self.features / f"{split}_image_ids.txt"

    def images(self, split):
        return self.features / f"{split}_images_{CACHE_SIZE}.npy"

    # CAPTIONS: the centred BGE-M3 vector of every row, and the train mean they were centred with.
    def full_captions(self, split):
        return self.features / f"{split}_text.npy"

    @property
    def caption_mean(self):
        return self.features / "caption_mean.npy"

    # REDUCED_CAPTIONS: the caption vectors reduced to EMBEDDING_SIZE, and the PCA that reduced them.
    # The size is in the name, so these never mix with the full BGE-M3 vectors.
    def captions(self, split):
        return self.features / f"{split}_text_{EMBEDDING_SIZE}.npy"

    @property
    def caption_pca(self):
        return self.features / f"caption_pca_{EMBEDDING_SIZE}.npy"

    # AUDIO: all frames of a split's clips end to end in one array, and where each clip starts in it.
    def audio(self, split):
        return self.features / f"{split}_audio_mels.npy", self.features / f"{split}_audio_offsets.npy"
