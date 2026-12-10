"""The results folder of a run, through training.run.Run, on tiny encoders in a temporary folder."""

import csv
import dataclasses
import json
import os
import time

import pytest
import torch
import torch.nn as nn

import models.encoders
import training.run
from training.model import Model, device
from training.run import FileCache, MemoryCache, Run
from training.setup import Encoder, Pair, Setup


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setitem(models.encoders.ARCHITECTURES, "tiny", lambda: nn.Linear(4, 3))


def make_setup(folder, **encoders):
    encoders = encoders or {"image": Encoder("tiny")}
    return Setup(output=folder, encoders={**encoders, "text": Encoder("bge_m3", frozen=True)}, pairs=[Pair("text", "image")], evaluate=[("text", "image")], epochs=2)


def same(first, second):
    return first.keys() == second.keys() and all(torch.equal(first[key].cpu(), second[key].cpu()) for key in first)


def training_state(model):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    return optimizer, scheduler, scaler


def test_class_subfolder(tmp_path):
    setup = make_setup(tmp_path / "run")
    assert Run(setup, "tiny").model_file == tmp_path / "run" / "model.pt"
    run = Run(setup, "tiny", ("DOG", "CAT"))
    assert run.folder == tmp_path / "run" / "cat_dog"
    assert run.checkpoint_file == tmp_path / "run" / "cat_dog" / "checkpoint.pt"


def test_save_best_then_load(tmp_path):
    setup = make_setup(tmp_path / "run")
    run, model = Run(setup, "tiny"), Model(setup)
    run.save_best(model, 3, {"text->image": {"R@1": 12.5}})
    saved = torch.load(run.model_file)
    assert list(saved) == ["image_encoder", "text_encoder", "temperatures", "metrics"]
    assert saved["metrics"] == {"epoch": 3, "text->image": {"R@1": 12.5}}
    assert json.loads(run.config_file.read_text())["best val"] == {"epoch": 3, "text->image": {"R@1": 12.5}}
    loaded = Run(setup, "tiny").load()
    assert same(loaded.encoders["image"].state_dict(), model.encoders["image"].state_dict())
    assert loaded.sources == {"image": run.model_file}


def test_load_needs_a_trained_model(tmp_path):
    with pytest.raises(SystemExit):
        Run(make_setup(tmp_path / "run"), "tiny").load()


def test_checkpoint_then_resume(tmp_path):
    setup = make_setup(tmp_path / "run")
    run, model = Run(setup, "tiny"), Model(setup)
    optimizer, scheduler, scaler = training_state(model)
    assert run.resume(model, optimizer, scheduler, scaler) is None
    model.encoders["image"](torch.ones(2, 4, device=device)).sum().backward()
    optimizer.step()
    scheduler.step()
    run.save_checkpoint(model, optimizer, scheduler, scaler, 4, (5.0, 1.0), 3)

    resumed = Model(setup)
    new_optimizer, new_scheduler, new_scaler = training_state(resumed)
    assert run.resume(resumed, new_optimizer, new_scheduler, new_scaler) == (5, (5.0, 1.0), 3)
    assert same(resumed.encoders["image"].state_dict(), model.encoders["image"].state_dict())
    assert new_scheduler.last_epoch == scheduler.last_epoch == 1
    assert same(new_optimizer.state_dict()["state"][0], optimizer.state_dict()["state"][0])


def test_resume_by_other_settings_stops(tmp_path):
    setup = make_setup(tmp_path / "run")
    model = Model(setup)
    Run(setup, "tiny").save_checkpoint(model, *training_state(model), 1, (5.0,), 1)
    # Patience may change; anything else may not.
    patient = dataclasses.replace(setup, patience=4)
    assert Run(patient, "tiny").resume(Model(patient), *training_state(Model(patient))) == (2, (5.0,), 1)
    longer = dataclasses.replace(setup, epochs=9)
    with pytest.raises(SystemExit):
        Run(longer, "tiny").resume(Model(longer), *training_state(Model(longer)))


def test_legacy_start_file(tmp_path):
    encoder = nn.Linear(4, 3)
    start = tmp_path / "old.pt"
    torch.save({"model": encoder.state_dict()}, start)
    setup = make_setup(tmp_path / "run", image=Encoder("tiny", start=start, frozen=True))
    run, model = Run(setup, "tiny"), Model(setup)
    run.load_start(model)
    assert same(model.encoders["image"].state_dict(), encoder.state_dict())
    # Nothing is trained, so no model.pt is needed for search.
    loaded = run.load()
    assert same(loaded.encoders["image"].state_dict(), encoder.state_dict())
    assert loaded.sources == {"image": start}


def test_legacy_model_file_is_the_trained_encoder(tmp_path):
    trained, start_encoder = nn.Linear(4, 3), nn.Linear(4, 3)
    start = tmp_path / "start.pt"
    torch.save({"audio_encoder": start_encoder.state_dict()}, start)
    setup = make_setup(tmp_path / "run", image=Encoder("tiny"), audio=Encoder("tiny", start=start, frozen=True))
    run = Run(setup, "tiny")
    run.folder.mkdir(parents=True)
    torch.save({"model": trained.state_dict()}, run.model_file)
    loaded = run.load()
    assert same(loaded.encoders["image"].state_dict(), trained.state_dict())
    # The frozen encoder is not the one a single-encoder file holds: it comes from where it starts.
    assert same(loaded.encoders["audio"].state_dict(), start_encoder.state_dict())
    assert loaded.sources == {"image": run.model_file, "audio": start}


def test_saved_frozen_encoder_wins_over_its_start(tmp_path):
    start = tmp_path / "start.pt"
    torch.save({"audio_encoder": nn.Linear(4, 3).state_dict()}, start)
    setup = make_setup(tmp_path / "run", image=Encoder("tiny"), audio=Encoder("tiny", start=start, frozen=True))
    run, model = Run(setup, "tiny"), Model(setup)
    run.save_best(model, 1, {})
    # The start file is retrained afterwards; the run keeps the copy it was trained with.
    torch.save({"audio_encoder": nn.Linear(4, 3).state_dict()}, start)
    loaded = run.load()
    assert same(loaded.encoders["audio"].state_dict(), model.encoders["audio"].state_dict())


def test_log_appends_rows(tmp_path):
    run = Run(make_setup(tmp_path / "run"), "tiny")
    run.log(1, 10.0, 0.001, 0.123456789, {}, {"text->image": {"R@1": 5.0}})
    run.log(2, 10.0, 0.001, 0.5, {}, {"text->image": {"R@1": 6.0}})
    with open(run.metrics_file, newline="") as file:
        assert list(csv.DictReader(file)) == [{"epoch": "1", "seconds": "10.0", "lr": "0.001", "loss": "0.123457", "val text->image R@1": "5.0"},
                                              {"epoch": "2", "seconds": "10.0", "lr": "0.001", "loss": "0.5", "val text->image R@1": "6.0"}]


class FakeSplit:
    def __init__(self, split, class_names=None):
        self.split, self.class_names = split, class_names


def trained(tmp_path, classes=None, cache=None):
    # A loaded model on tiny encoders whose embed_all counts its calls; the Split is made up.
    setup = make_setup(tmp_path / "run")
    run = Run(setup, "tiny", classes)
    run.save_best(Model(setup), 1, {})
    model = run.load(cache or MemoryCache())
    model.calls = []
    def embed_all(modality, data):
        model.calls.append((data.split, modality))
        return torch.full((2, 3), float(len(model.calls)))
    model.embed_all = embed_all
    return run, model


@pytest.fixture
def fake_split(monkeypatch):
    monkeypatch.setattr(training.run, "Split", FakeSplit)


def test_embedded_split_has_the_model_classes(tmp_path, fake_split):
    _, model = trained(tmp_path, ("CAT",))
    data, embeddings = model.embedded("val", "image")
    assert (data.split, data.class_names) == ("val", ("CAT",))
    assert model.split("train").class_names == ("CAT",)
    assert embeddings.shape == (2, 3)


def test_embedded_cache_hit(tmp_path, fake_split):
    _, model = trained(tmp_path)
    _, first = model.embedded("val", "image")
    _, again = model.embedded("val", "image")
    assert torch.equal(again.cpu(), first.cpu()) and model.calls == [("val", "image")]
    # Each split has its own entry.
    model.embedded("train", "image")
    assert model.calls == [("val", "image"), ("train", "image")]


def test_embedded_cache_is_out_of_date_once_the_weights_change(tmp_path, fake_split):
    run, model = trained(tmp_path)
    model.embedded("val", "image")
    later = time.time() + 10
    os.utime(run.model_file, (later, later))
    _, embeddings = model.embedded("val", "image")
    assert embeddings[0, 0] == 2.0 and len(model.calls) == 2


def test_embedded_cache_names_the_classes(tmp_path, fake_split):
    cache = MemoryCache()
    run, model = trained(tmp_path, ("DOG", "CAT"), cache)
    model.embedded("val", "image")
    assert list(cache.entries) == [run.model_file.parent / "val_image_embeddings_cat_dog.pt"]
    # A model of every class shares nothing with it.
    every_cache = MemoryCache()
    every_run, every = trained(tmp_path, None, every_cache)
    every.embedded("val", "image")
    assert list(every_cache.entries) == [every_run.model_file.parent / "val_image_embeddings.pt"]


def test_embedded_cache_on_disk(tmp_path, fake_split):
    run, model = trained(tmp_path, ("CAT",), FileCache())
    _, first = model.embedded("val", "image")
    assert (run.folder / "val_image_embeddings_cat.pt").exists()
    _, again = model.embedded("val", "image")
    assert torch.equal(again.cpu(), first.cpu()) and len(model.calls) == 1


def test_output_file_is_next_to_the_encoder_weights(tmp_path):
    start = tmp_path / "other" / "model.pt"
    start.parent.mkdir()
    torch.save({"audio_encoder": nn.Linear(4, 3).state_dict(), "image_encoder": nn.Linear(4, 3).state_dict()}, start)
    setup = make_setup(tmp_path / "run", image=Encoder("tiny"), audio=Encoder("tiny", start=start, frozen=True))
    run = Run(setup, "tiny")
    run.save_best(Model(setup), 1, {})
    # The frozen audio encoder is saved with the run, so both come from its model.pt.
    model = run.load()
    assert model.output_file("image", "map.png") == run.folder / "map.png"
    assert model.output_file("audio", "map.png") == run.folder / "map.png"
    # A setup that trains nothing loads straight from where it starts.
    frozen_only = Run(make_setup(tmp_path / "frozen", image=Encoder("tiny", start=start, frozen=True)), "tiny").load()
    assert frozen_only.output_file("image", "map.png") == start.parent / "map.png"
