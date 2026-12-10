from pathlib import Path

import pytest

from common import CACHE_SIZE, EMBEDDING_SIZE
from data_processing.layout import AUDIO, Layout, require


def test_default_names_are_the_files_under_data():
    layout = Layout()
    assert layout.spoken_coco("train") == Path("data/raw/SpokenCOCO_train.json")
    assert layout.image("val", "000000123456") == Path("data/raw/val/000000123456.jpg")
    assert layout.wav("val", "000000123456_2.wav") == Path("data/raw/val/000000123456_2.wav")
    assert layout.metadata("train") == Path("data/train_meta.csv")
    assert layout.image_ids("train") == Path("data/features/train_image_ids.txt")
    assert layout.images("train") == Path(f"data/features/train_images_{CACHE_SIZE}.npy")
    assert layout.full_captions("val") == Path("data/features/val_text.npy")
    assert layout.captions("val") == Path(f"data/features/val_text_{EMBEDDING_SIZE}.npy")
    assert layout.caption_mean == Path("data/features/caption_mean.npy")
    assert layout.caption_pca == Path(f"data/features/caption_pca_{EMBEDDING_SIZE}.npy")
    assert layout.audio("train") == (Path("data/features/train_audio_mels.npy"), Path("data/features/train_audio_offsets.npy"))


def test_another_root_moves_every_file(tmp_path):
    layout = Layout(tmp_path)
    assert layout.metadata("val") == tmp_path / "val_meta.csv"
    assert layout.image("val", "a") == tmp_path / "raw" / "val" / "a.jpg"
    assert layout.captions("val").parent == tmp_path / "features"


def test_require_names_the_missing_file_and_the_step(tmp_path):
    mels, offsets = Layout(tmp_path).audio("val")
    mels.parent.mkdir()
    mels.touch()
    require(AUDIO, mels)
    with pytest.raises(SystemExit) as error:
        require(AUDIO, mels, offsets)
    assert str(error.value) == f"{offsets} is missing: run python3 data_processing/cache_audio.py first."
