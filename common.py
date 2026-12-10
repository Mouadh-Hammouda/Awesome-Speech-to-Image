import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

DATA_DIR = Path("data")
RAW_DIR = Path("data/raw")
SPLITS = ["train", "val"]
RESULTS_DIR = Path("results")

LOAD_SIZE = 140
IMAGE_SIZE = 128
EMBEDDING_SIZE = 512
TEMPERATURE = 0.05
# Use None to train on every image.
TRAIN_CLASSES = None

# Class name -> caption words that put an image in that class.
# class_of() uses the first match; keep PEOPLE last so objects take priority.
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


def results_directory(class_names=None):
    if class_names is None:
        return RESULTS_DIR
    return RESULTS_DIR / "_".join(sorted(name.lower() for name in class_names))


def create_run_directory(class_names=None):
    directory = results_directory(class_names)
    directory.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc)
    while True:
        run_directory = directory / f"training_{timestamp:%Y-%m-%d_%H-%M-%S-%f}"
        try:
            run_directory.mkdir()
            return run_directory
        except FileExistsError:
            timestamp += timedelta(microseconds=1)


def model_file(class_names=None):
    directory = results_directory(class_names)
    legacy_directory = RESULTS_DIR / "image_to_caption_bge_m3_fixed_lr" / directory.relative_to(RESULTS_DIR)
    timestamp_pattern = "????-??-??_??-??-??-??????"
    run_models = [
        *directory.glob(f"training_{timestamp_pattern}/model.pt"),
        *legacy_directory.glob(f"{timestamp_pattern}/model.pt"),
    ]
    return max(
        (path for path in run_models if path.is_file()),
        key=lambda path: path.parent.name.removeprefix("training_"),
        default=legacy_directory / "model.pt",
    )


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def print_progress(label, done, total, start_time):
    elapsed_minutes = (time.monotonic() - start_time) / 60
    remaining_minutes = elapsed_minutes / done * (total - done)
    print(f"{label}: {done}/{total}  {elapsed_minutes:.0f} min elapsed, ~{remaining_minutes:.0f} min left   ", end="\r")
