import csv

import numpy as np
import pytest
import torch

from common import CLASSES, EMBEDDING_SIZE
from data_processing.caption_data import class_votes
from data_processing.dataset import Split
from data_processing.layout import Layout

CAT, DOG, OTHER = list(CLASSES).index("CAT"), list(CLASSES).index("DOG"), len(CLASSES)
# Rows out of image order, as in a real metadata file; image "c" has captions naming no class, "d" has none at all.
ROWS = [
    ("a", "A CAT ON A MAT"),
    ("b", "A DOG IN THE PARK"),
    ("a", "A KITTEN ASLEEP"),
    ("c", "A BOWL OF FRUIT"),
    ("b", "TWO PUPPIES PLAYING"),
    ("a", "A DOG AND A CAT"),
    ("c", "A HOT DOG ON A PLATE"),
]
IMAGE_IDS = ["a", "b", "c", "d"]


@pytest.fixture
def layout(tmp_path):
    layout = Layout(tmp_path)
    layout.features.mkdir()
    with open(layout.metadata("test"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["row", "audio_filename", "image_id", "caption"])
        for row, (image_id, caption) in enumerate(ROWS):
            writer.writerow([row, f"{image_id}_{row}.wav", image_id, caption])
    layout.image_ids("test").write_text("\n".join(IMAGE_IDS))
    # Caption vector i is filled with i, so a vector says which row it came from.
    vectors = np.repeat(np.arange(len(ROWS), dtype=np.float32)[:, None], EMBEDDING_SIZE, axis=1)
    np.save(layout.captions("test"), vectors)
    return layout


@pytest.fixture
def split(layout):
    return lambda class_names=None: Split("test", class_names, layout)


def vector_rows(data, rows):
    return data.captions[rows][:, 0].long().tolist()


def test_rows_join_their_images(split, tmp_path):
    data = split()
    assert data.image_ids == IMAGE_IDS
    assert data.image_files == [tmp_path / "raw" / "test" / f"{image_id}.jpg" for image_id in IMAGE_IDS]
    assert data.caption_images.tolist() == [0, 1, 0, 2, 1, 0, 2]
    assert data.image_rows == [[0, 2, 5], [1, 4], [3, 6], []]
    assert vector_rows(data, data.image_rows[1]) == [1, 4]
    assert data.count("text") == len(ROWS) and data.count("image") == len(IMAGE_IDS)


def test_texts_are_capitalised(split):
    data = split()
    assert data.texts[0] == "A cat on a mat"
    assert data.image_texts(0) == ["A cat on a mat", "A kitten asleep", "A dog and a cat"]
    assert data.image_texts(3) == []
    # Class matching sees the capitalised texts as it sees the raw upper-case captions.
    assert [class_votes([text]) for text in data.texts] == [class_votes([caption]) for _, caption in ROWS]


def test_classes(split):
    data = split()
    # "a" names a dog only once, below the two votes a class needs; "hot dog" is food.
    assert data.image_classes[:, [CAT, DOG]].tolist() == [[True, False], [False, True], [False, False], [False, False]]
    assert data.image_main_classes.tolist() == [CAT, DOG, OTHER, OTHER]
    assert [data.main_class_name(image) for image in range(4)] == ["CAT", "DOG", None, None]


def test_class_filter_keeps_rows_of_kept_images(split):
    data = split(["DOG"])
    assert data.image_ids == ["b"]
    assert data.caption_images.tolist() == [0, 0]
    assert data.image_rows == [[0, 1]]
    assert data.texts == ["A dog in the park", "Two puppies playing"]
    assert vector_rows(data, [0, 1]) == [1, 4]
    assert data.main_class_name(0) == "DOG"
    assert torch.equal(data.image_of("text"), data.caption_images)


def test_missing_files_name_the_step_that_writes_them(split, layout):
    layout.captions("test").unlink()
    with pytest.raises(SystemExit, match=r"test_text_\d+\.npy is missing: run python3 data_processing/reduce_caption_features\.py first\."):
        split().captions
    with pytest.raises(SystemExit, match=r"test_audio_mels\.npy is missing: run python3 data_processing/cache_audio\.py first\."):
        split().clips([0])
    layout.image_ids("test").unlink()
    with pytest.raises(SystemExit, match=r"test_image_ids\.txt is missing: run python3 data_processing/cache_images\.py first\."):
        split()
