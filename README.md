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

Each model is trained by a setup in `training/setups/`. A setup plugs encoders together: where each one starts from, which are frozen, which pairs are trained against each other and with which loss, and what is reported. Train one with:

```shell
source .venv/bin/activate
python3 train.py image_to_caption                    # plain image CNN into the BGE-M3 caption space
python3 train.py speech_to_caption                   # audio CNN into the same space, from spoken captions only
python3 train.py speech_to_image                     # the two above together: nothing to train, only evaluates speech -> image
python3 train.py speech_to_image_tuned               # the audio CNN fine-tuned against the frozen image CNN
python3 train.py image_resnet                        # residual image CNN, trained like image_to_caption
python3 train.py image_to_caption --classes CAT DOG  # on cat and dog images only, saved under cat_dog/
```

The image CNN and the audio CNN both map into the same 256-d caption space, so speech finds images without the audio CNN ever seeing one. Both trained models are included, as `results/image_to_caption/model.pt` and `results/speech_to_caption/model.pt`, so training is only needed to replace them. A stopped run resumes from its last finished epoch when the same command is run again. Each run writes `training_metrics.csv`, `training_curves.png`, `run_config.json` and a confusion matrix next to its model. To try a new combination, copy a setup file and change it.

```shell
python3 retrieval/search_images_by_caption.py   # type a caption
python3 retrieval/search_images_by_speech.py    # hold to talk
python3 tools/plot_training.py [setup ...]      # training curves, and a comparison of several runs
python3 tools/compare_runs.py                   # every run and its best val result
python3 tools/image/debugging.py
python3 tools/image/semantic_map.py
python3 tools/image/pca_features.py
python3 tools/speech/evaluate.py
python3 tools/speech/nearest_captions.py
python3 tools/speech/semantic_map.py
```

Each search script and tool names the setup it uses in `MODEL_SETUP` at its top. To print an architecture, run e.g. `python3 models/plain_cnn.py` or `python3 models/audio_cnn.py`.

## Code layout

```text
train.py                               Trains one setup: python3 train.py <setup>
common.py                              Shared settings, paths, and helpers
models/
    encoders.py                        Every encoder architecture, by name
    plain_cnn.py                       Image CNN
    image_resnet.py                    Residual image CNN
    audio_cnn.py                       Audio CNN
    caption_text_encoder.py            Frozen BGE-M3 caption encoder, and its stored vectors as a setup's text encoder
data_processing/
    download_raw_dataset.py            Dataset downloader
    generate_metadata.py               Metadata preparation
    cache_images.py                    Image cache
    cache_audio.py                     Spectrogram cache
    extract_caption_features.py        Caption vectors
    reduce_caption_features.py         PCA to 256-d
    layout.py                          The name of every prepared data file, under one data root
    dataset.py                         One split: images, caption vectors, and spoken captions, loaded when first used
    caption_data.py                    Classes of an image, from its captions
    audio_data.py                      Log-mel extraction, padding, and speech augmentation
    augment.py                         Image resizing and augmentation
training/
    setup.py                           Encoder, Pair, and Setup: the pieces a setup is made of
    setups/                            One file per trained model
    model.py                           A setup's encoders together; loads trained models back
    batches.py                         An epoch's batches, and which inputs are each other's own
    trainer.py                         Training loop, model selection, logging, checkpoint resume
    losses.py                          Contrastive loss and learnable temperature
    evaluation.py                      Search metrics, for training and the tools: own targets, recall, class precision
    console.py                         Progress bar of training
    plots.py                           Training curves and confusion matrix plots
retrieval/
    image_index.py                     Images of a split as a trained encoder sees them, ranked against a query
    speech_retrieval.py                Live speech from the microphone
    search_images_by_caption.py        Caption search interface
    search_images_by_speech.py         Hold-to-talk speech search interface
    result_grid.py                     Result grid of the search windows
tools/
    plot_training.py                   Curves of one or more runs
    compare_runs.py                    Table of every run
    image/                             Diagnostics, semantic map, layer features
    speech/                            Evaluation, nearest captions, semantic map
```

Dataset files remain in `data/`, and model checkpoints remain in `results/`, one folder per setup. Earlier experiments are kept in `results/archive/`.
