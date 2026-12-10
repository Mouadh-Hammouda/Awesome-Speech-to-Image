"""A run's results read back as values through training.run.Results, and the plots and comparison made from them."""

import matplotlib
import pytest
import torch.nn as nn

import models.encoders
from tools.compare_runs import row
from training.model import Model
from training.plots import plot_run, plot_runs
from training.run import Results, Run, column, parse_column
from training.setup import Encoder, Pair, Setup

matplotlib.use("Agg")

METRICS = ("R@1", "R@5", "R@10", "MRR", "median rank", "own cos", "other cos", "class P@10")


@pytest.fixture(autouse=True)
def tiny(monkeypatch):
    monkeypatch.setitem(models.encoders.ARCHITECTURES, "tiny", lambda: nn.Linear(4, 3))


def make_setup(folder):
    return Setup(output=folder, encoders={"audio": Encoder("tiny"), "image": Encoder("tiny"), "text": Encoder("bge_m3", frozen=True)},
                 pairs=[Pair("audio", "image")], evaluate=[("audio", "image"), ("audio", "text")], epochs=3)


def results(epoch):
    return {search: {metric: float(epoch * 10 + index) for index, metric in enumerate(METRICS)} for search in ("audio->image", "audio->text")}


def logged_run(folder, epochs=3, train=True):
    run = Run(make_setup(folder), "tiny")
    for epoch in range(1, epochs + 1):
        run.log(epoch, 2.5, 0.01 / epoch, 1.0 / epoch, {"audio->image": 0.07}, results(epoch), {"audio->image": {"R@1": epoch * 20.0}} if train else None)
    return run


def test_column_round_trip():
    assert column("val", "audio->image", "median rank") == "val audio->image median rank"
    assert parse_column("val audio->image median rank") == ("val", "audio->image", "median rank")
    assert parse_column("temperature audio->image") is None
    assert parse_column("loss") is None


def test_history(tmp_path):
    history = logged_run(tmp_path / "run").results().history()
    assert history.epochs == [1, 2, 3]
    assert history.loss == pytest.approx([1.0, 0.5, 1 / 3], rel=1e-5)
    assert history.lr == pytest.approx([0.01, 0.005, 0.01 / 3], rel=1e-5)
    assert history.temperatures == {"audio->image": [0.07, 0.07, 0.07]}
    assert history.searches() == ["audio->image", "audio->text"]
    assert history.results["val"]["audio->text"]["median rank"] == [14.0, 24.0, 34.0]
    assert history.results["train"] == {"audio->image": {"R@1": [20.0, 40.0, 60.0]}}


def test_history_of_an_empty_folder(tmp_path):
    assert Results(tmp_path).history() is None
    assert Results(tmp_path).best() is None


def test_best_after_save_best(tmp_path):
    run = Run(make_setup(tmp_path / "run"), "tiny")
    model = Model(run.setup)
    run.write_config(model)
    assert run.results().best() is None
    run.save_best(model, 2, results(2))
    best = Results(run.folder).best()
    assert (best.epoch, best.search) == (2, "audio->image")
    assert best.metrics == results(2)["audio->image"]
    assert best.results == results(2)
    assert Results(run.folder).setup_name() == "tiny"


def test_compare_row(tmp_path):
    run = Run(make_setup(tmp_path / "run"), "tiny")
    model = Model(run.setup)
    run.write_config(model)
    assert row(run.results(), "run").endswith("    -  (no epoch yet)")
    run.save_best(model, 2, results(2))
    assert row(run.results(), "run").endswith("    2  audio->image R@1/5/10 20.0/21.0/22.0, median rank 24")


def test_plots(tmp_path):
    first = logged_run(tmp_path / "first").results()
    assert plot_run(first) == first.folder / "training_curves.png"
    assert first.metrics_file.exists() and (first.folder / "training_curves.png").stat().st_size > 0
    # A shorter run without train results plots next to it all the same.
    second = logged_run(tmp_path / "second", epochs=2, train=False).results()
    plot_runs([first, second], tmp_path / "comparison.png")
    assert (tmp_path / "comparison.png").stat().st_size > 0
