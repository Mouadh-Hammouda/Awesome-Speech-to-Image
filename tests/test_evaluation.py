"""Search evaluation on tiny hand-built searches whose ranks and class layout are known."""

from types import SimpleNamespace

import pytest
import torch

from training import evaluation
from training.evaluation import CLASS_NAMES, Search, embed, evaluate

CAT, DOG, PEOPLE = (CLASS_NAMES.index(name) for name in ("CAT", "DOG", "PEOPLE"))


class Data:
    # A Split stand-in: rows (audio, text) with the image of each, and each image's classes and main class.
    def __init__(self, caption_images, classes=None, main_classes=None):
        self.caption_images = torch.tensor(caption_images)
        images = int(self.caption_images.max()) + 1
        self.image_classes = torch.zeros(images, len(CLASS_NAMES), dtype=torch.bool) if classes is None else classes
        self.image_main_classes = torch.full((images,), len(CLASS_NAMES)) if main_classes is None else main_classes

    def count(self, modality):
        return len(self.image_of(modality))

    def image_of(self, modality):
        return self.caption_images if modality in ("audio", "text") else torch.arange(len(self.image_classes))


# Rows 0 and 1 are captions of image 0, row 2 of image 1, row 3 of image 2.
DATA = Data([0, 0, 1, 2])
# The cosine of each of 4 queries to each of 4 targets; with the targets as the identity, the queries are these scores.
SCORES = torch.tensor([
    [0.1, 0.9, 0.0, 0.0],
    [0.0, 0.5, 0.2, 0.1],
    [0.3, 0.2, 0.1, 0.4],
    [0.0, 0.0, 0.6, 0.5],
])


def search(data, query, target, query_vectors, target_vectors, **options):
    return Search(data, {query: query_vectors, target: target_vectors}, query, target, **options)


def test_row_to_row_owns_the_exact_row():
    metrics = search(DATA, "audio", "text", SCORES, torch.eye(4)).metrics()
    # Ranks of the own row: 2, 1, 4, 2.
    assert metrics["R@1"] == pytest.approx(25.0)
    assert metrics["R@5"] == pytest.approx(100.0)
    assert metrics["MRR"] == pytest.approx((1 / 2 + 1 + 1 / 4 + 1 / 2) / 4)
    assert metrics["median rank"] == 2
    assert metrics["own cos"] == pytest.approx((0.1 + 0.5 + 0.1 + 0.5) / 4)
    assert metrics["other cos"] == pytest.approx((0.3 + 0.1 + 0.3 + 0.2) / 4)


def test_row_to_row_by_image_owns_every_caption_of_the_photo():
    found = search(DATA, "audio", "text", SCORES, torch.eye(4), by_image=True)
    # Query 0 now owns rows 0 and 1, and row 1 scores highest.
    assert found.ranks().tolist() == [1, 1, 4, 2]
    assert found.metrics()["own cos"] == pytest.approx((0.9 + 0.5 + 0.1 + 0.5) / 4)


def test_row_to_image_owns_the_image():
    scores = torch.tensor([
        [0.2, 0.5, 0.1],
        [0.7, 0.1, 0.0],
        [0.3, 0.2, 0.4],
        [0.1, 0.0, 0.3],
    ])
    found = search(DATA, "audio", "image", scores, torch.eye(3))
    assert found.ranks().tolist() == [2, 1, 3, 1]
    assert found.metrics()["R@1"] == pytest.approx(50.0)


def test_image_to_row_owns_every_row_of_the_image():
    scores = torch.tensor([
        [0.1, 0.4, 0.5, 0.0],
        [0.6, 0.0, 0.2, 0.1],
        [0.0, 0.3, 0.2, 0.1],
    ])
    found = search(DATA, "image", "text", scores, torch.eye(4))
    # Image 0's best own row (row 1, 0.4) has row 2 above it; image 1 owns row 2; image 2 owns row 3.
    assert found.ranks().tolist() == [2, 2, 3]
    assert found.metrics()["own cos"] == pytest.approx((0.4 + 0.2 + 0.1) / 3)


def test_chunks_give_the_same_result(monkeypatch):
    torch.manual_seed(0)
    data = Data(torch.randint(0, 12, (40,)).tolist() + list(range(12)), torch.rand(12, len(CLASS_NAMES)) < 0.4, torch.randint(0, len(CLASS_NAMES) + 1, (12,)))
    vectors = torch.nn.functional.normalize(torch.randn(len(data.caption_images), 8), dim=1)
    for query, target in (("audio", "text"), ("audio", "image"), ("image", "text")):
        query_vectors, target_vectors = (vectors if modality != "image" else vectors[:12] for modality in (query, target))
        whole = search(data, query, target, query_vectors, target_vectors)
        monkeypatch.setattr(evaluation, "CHUNK_SIZE", 3)
        chunked = search(data, query, target, query_vectors, target_vectors)
        assert chunked.metrics(per_class=True) == pytest.approx(whole.metrics(per_class=True))
        assert torch.equal(chunked.ranks(), whole.ranks())
        assert torch.allclose(chunked.confusion(), whole.confusion())
        monkeypatch.undo()


def class_layout():
    # 4 cat images and 16 dog images, the dogs also with people; every cat image embeds the same, and so does every dog image.
    classes = torch.zeros(20, len(CLASS_NAMES), dtype=torch.bool)
    classes[:4, CAT], classes[4:, DOG], classes[4:, PEOPLE] = True, True, True
    main_classes = torch.tensor([CAT] * 4 + [DOG] * 16)
    vectors = torch.zeros(20, 2)
    vectors[:4, 0], vectors[4:, 1] = 1.0, 1.0
    return Data(list(range(20)), classes, main_classes), vectors


def test_class_precision():
    data, vectors = class_layout()
    metrics = search(data, "image", "image", vectors, vectors).metrics(per_class=True)
    # A cat's top 10: the 4 cats and 6 dogs; a dog's: 10 dogs. People are not averaged.
    assert metrics["CAT P@10"] == pytest.approx(40.0)
    assert metrics["DOG P@10"] == pytest.approx(100.0)
    assert metrics["PEOPLE P@10"] == pytest.approx(100.0)
    assert metrics["class P@10"] == pytest.approx(70.0)
    assert metrics["CAT lift@10"] == pytest.approx(0.4 / (4 / 20))
    assert metrics["DOG lift@10"] == pytest.approx(1.0 / (16 / 20))
    assert metrics["class lift@10"] == pytest.approx((2.0 + 1.25) / 2)
    assert metrics["CAT queries"] == 4 and metrics["DOG queries"] == 16
    assert metrics["CAT R@1"] == pytest.approx(100.0)
    assert "CAR P@10" not in metrics


def test_per_class_only_adds_keys():
    data, vectors = class_layout()
    found = search(data, "image", "image", vectors, vectors)
    plain = found.metrics()
    assert list(plain) == ["R@1", "R@5", "R@10", "MRR", "median rank", "own cos", "other cos", "class P@10"]
    assert {key: value for key, value in found.metrics(per_class=True).items() if key in plain} == plain


def test_confusion():
    data, vectors = class_layout()
    matrix = search(data, "image", "image", vectors, vectors).confusion()
    assert matrix[CAT, CAT] == pytest.approx(40.0) and matrix[CAT, DOG] == pytest.approx(60.0)
    assert matrix[DOG, DOG] == pytest.approx(100.0)
    assert matrix.sum() == pytest.approx(200.0)


class Model:
    # Embeds an input as its row of a fixed table, like Model.embed_all.
    def __init__(self, tables, searches):
        self.tables, self.setup = tables, SimpleNamespace(evaluate=searches)

    def embed_all(self, modality, data, indices=None):
        return self.tables[modality] if indices is None else self.tables[modality][indices]


def test_evaluate_runs_every_search_on_the_first_images():
    model = Model({"audio": SCORES, "text": torch.eye(4), "image": torch.eye(4)[:3]}, [("audio", "text"), ("text", "image")])
    results = evaluate(model, DATA)
    assert list(results) == ["audio->text", "text->image"]
    assert results["audio->text"] == search(DATA, "audio", "text", SCORES, torch.eye(4)).metrics()
    # The first 2 images keep rows 0-2: query 2's own row 2 now has rows 0 and 1 above it, and row 3 is gone.
    first = evaluate(model, DATA, image_count=2)["audio->text"]
    embeddings = embed(model, DATA, ("audio", "text"), image_count=2)
    assert len(embeddings["audio"]) == 3
    assert Search(DATA, embeddings, "audio", "text", image_count=2).ranks().tolist() == [2, 1, 3]
    assert first["MRR"] == pytest.approx((1 / 2 + 1 + 1 / 3) / 3)
