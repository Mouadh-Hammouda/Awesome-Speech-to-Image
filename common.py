"""Shared settings and helpers for data preparation, training, and retrieval."""

import re
import time
from pathlib import Path

import torch

DATA_DIR = Path("data")
RAW_DIR = Path("data/raw")
# Prepared data from data_processing/.
FEATURES_DIR = DATA_DIR / "features"
SPLITS = ["train", "val"]

# Larger than the CNN input, so random crops keep detail.
CACHE_SIZE = 224
IMAGE_SIZE = 128
TEXT_MODEL = "BAAI/bge-m3"
# Size of the space shared by images, captions and speech.
EMBEDDING_SIZE = 256

# Log-mel speech: 25 ms windows every 10 ms, clips cut at 10 s.
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
MAX_FRAMES = 1000

# Caption words per class, for diagnostics and for training on some classes only.
CLASSES = {
    "CAT": {"CAT", "CATS", "KITTEN", "KITTENS", "KITTY"},
    "DOG": {"DOG", "DOGS", "PUPPY", "PUPPIES"},
    "PIZZA": {"PIZZA", "PIZZAS"},
    "CAR": {"CAR", "CARS", "AUTOMOBILE", "AUTOMOBILES", "TAXI", "TAXIS", "SEDAN", "SEDANS", "SUV", "SUVS"},
    "BUILDING": {"BUILDING", "BUILDINGS", "HOUSE", "HOUSES", "SKYSCRAPER", "SKYSCRAPERS", "TOWER", "TOWERS"},
    "PLANE": {"PLANE", "PLANES", "AIRPLANE", "AIRPLANES", "AEROPLANE", "AEROPLANES", "AIRCRAFT", "AIRLINER", "AIRLINERS"},
    "COMPUTER": {"PC", "COMPUTER", "COMPUTERS", "LAPTOP", "LAPTOPS", "DESKTOP", "MACBOOK", "IMAC"},
    "PEOPLE": {
        "PERSON", "PEOPLE", "MAN", "MEN", "WOMAN", "WOMEN", "BOY", "BOYS", "GIRL", "GIRLS",
        "CHILD", "CHILDREN", "BABY", "BABIES", "KID", "KIDS", "TODDLER", "TODDLERS",
        "ADULT", "ADULTS", "CROWD", "CROWDS", "HUMAN", "HUMANS", "GENTLEMAN", "GENTLEMEN", "LADY", "LADIES",
    },
}

# Removed from a caption before matching: food and rail cars, and "baby" before an animal.
NOT_CLASS_PHRASES = re.compile(
    r"\b(?:HOT|CHILI|CHEESE|CORN) DOGS?\b"
    r"|\b(?:TRAIN|SUBWAY|RAIL|CABLE|TROLLEY) CARS?\b"
    r"|\bBABY (?=(?:ANIMAL|BEAR|BIRD|CALF|CALVE|CAT|COW|DOG|DUCK|ELEPHANT|GIRAFFE|GOAT|HORSE|MONKEY|SHEEP|ZEBRA)S?\b)"
)


def class_suffix(class_names=None):
    return "all" if class_names is None else "_".join(sorted(name.lower() for name in class_names))


def model_file(results_dir, class_names=None):
    # A model trained on only some classes gets its own folder, e.g. cat_dog/, so it never overwrites another.
    if class_names is None:
        return results_dir / "model.pt"
    return results_dir / class_suffix(class_names) / "model.pt"


def caption_file(split):
    # The size is in the name, so these never mix with the full BGE-M3 vectors in {split}_text.npy.
    return FEATURES_DIR / f"{split}_text_{EMBEDDING_SIZE}.npy"


def audio_files(split):
    # All frames of a split's clips end to end in one array, and where each clip starts in it.
    return FEATURES_DIR / f"{split}_audio_mels.npy", FEATURES_DIR / f"{split}_audio_offsets.npy"


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_progress(label, done, total, start_time):
    elapsed_minutes = (time.monotonic() - start_time) / 60
    remaining_minutes = elapsed_minutes / done * (total - done)
    print(f"{label}: {done}/{total}  {elapsed_minutes:.0f} min elapsed, ~{remaining_minutes:.0f} min left   ", end="\r", flush=True)
