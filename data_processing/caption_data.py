"""The classes of an image, from the words of its captions."""
import torch
from common import CLASSES, NOT_CLASS_PHRASES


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
