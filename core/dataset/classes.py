"""The classes of an image, from the words of its captions."""

import re

import torch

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

# Captions that must name a class for the image to have it.
MIN_CAPTION_VOTES = 2


def class_votes(captions):
    # For each class in CLASSES, how many of the captions name it. Upper case, as the class words are, so Split.texts match too.
    word_sets = [set(NOT_CLASS_PHRASES.sub("", caption.upper()).split()) for caption in captions]
    return [sum(bool(words & class_words) for words in word_sets) for class_words in CLASSES.values()]


def class_labels(captions):
    # Every class with enough votes: an image can have several classes (a dog in a car) or none.
    return [votes >= MIN_CAPTION_VOTES for votes in class_votes(captions)]


def main_class(captions):
    # The index of the one class most captions name, or None if no class has enough votes or two classes tie; for plots that need one colour per image.
    votes = class_votes(captions)
    best = max(range(len(votes)), key=votes.__getitem__)
    clear = votes[best] >= MIN_CAPTION_VOTES and sorted(votes)[-2] < votes[best]
    return best if clear else None


def image_classes(rows, caption_images, image_count):
    # Each image's classes (one column per class in CLASSES) from the words of its captions, and its one main class (len(CLASSES) = OTHER).
    image_captions = [[] for _ in range(image_count)]
    for row, image in zip(rows, caption_images.tolist()):
        image_captions[image].append(row["caption"])
    main_classes = [main_class(captions) for captions in image_captions]
    return torch.tensor([class_labels(captions) for captions in image_captions]), torch.tensor([len(CLASSES) if index is None else index for index in main_classes])
