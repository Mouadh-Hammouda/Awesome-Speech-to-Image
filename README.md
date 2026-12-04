## Timeline

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %d.%m

    section M1
    Image → text-caption CNN                  :m1, 2026-10-23, 2026-11-06
    Presentation                              :milestone, 2026-11-06, 0d

    section M2
    Retrain CNN to SENSE space                :m2, 2026-11-06, 2026-11-20

    section M3
    Audio → text-caption CNN                  :m3, 2026-11-20, 2026-12-18
    Presentation                              :milestone, 2026-12-18, 0d

    section M4
    Full audio-to-image pipeline              :m4, 2026-12-18, 2027-01-13
    Presentation                              :milestone, 2027-01-13, 0d
```

## Setup

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Run all commands from the repository root. Skip a step when its output already exists.

```shell
python3 data_processing/download_raw_dataset.py       # images and audio into data/raw/
python3 data_processing/generate_metadata.py          # data/{train,val}_meta.csv
python3 data_processing/cache_images.py               # resized images
python3 data_processing/extract_caption_features.py   # BGE-M3 caption vectors
python3 data_processing/reduce_caption_features.py    # caption vectors reduced to 256-d (PCA)
python3 data_processing/cache_audio.py                # log-mel spectrograms of the spoken captions
```

## Run

```shell
source .venv/bin/activate
python3 training/train_plain_cnn.py
python3 training/train_speech_to_caption.py
python3 retrieval/search_images_by_caption.py
python3 tools/image/debugging.py
python3 tools/speech/evaluate.py
```

The image CNN and the audio CNN both map into the same 256-d caption space. The image CNN learns from images and their captions, the audio CNN from spoken captions and their text; it never sees an image. Both trained models are included, as `results/image_to_caption/model.pt` and `results/speech_to_caption/model.pt`, so training is only needed to replace them.

## Code layout

```text
common.py                              Shared settings, paths, and helpers
models/
    plain_cnn.py                       Image CNN
    audio_cnn.py                       Audio CNN
    image_cnn.py                       Loads the saved image CNN
    caption_text_encoder.py            Frozen BGE-M3 caption encoder
data_processing/
    download_raw_dataset.py            Dataset downloader
    generate_metadata.py               Metadata preparation
    cache_images.py                    Image cache
    cache_audio.py                     Spectrogram cache
    extract_caption_features.py        Caption vectors
    reduce_caption_features.py         PCA to 256-d
    caption_data.py                    Images and caption vectors of a split
    audio_data.py                      Spoken captions and caption vectors of a split
    augment.py                         Image resizing and augmentation
training/
    train_plain_cnn.py                 Trains the image CNN
    train_speech_to_caption.py         Trains the audio CNN
    metrics.py                         Retrieval metrics
    console.py                         Terminal output of image training
retrieval/
    caption_retrieval.py               Image model loading and image embeddings
    speech_retrieval.py                Audio model loading and speech embeddings
    search_images_by_caption.py        Caption search interface
    result_grid.py                     Result grid of the search window
tools/
    image/                             Run comparison, diagnostics, training curves
    speech/                            Evaluation, nearest captions, training curves
```

Dataset files remain in `data/`, and model checkpoints remain in `results/`.
