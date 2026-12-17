# Speech to Image

Find images by speaking. An image CNN and an audio CNN are each trained to map into the same 256-d caption space, built from BGE-M3 caption vectors reduced with PCA. Because both land in that space, speech finds images even though the audio CNN never sees an image during training.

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

Run every command from the repository root with the environment active.

## Data

```shell
python3 -m scripts.prepare                  # every step whose files are missing, in order
python3 -m scripts.prepare cache_audio      # one step, even if its files exist
```

The steps, in order:

1. `download_raw_dataset`: images and audio into `data/raw/`
2. `generate_metadata`: `data/{train,val}_meta.csv`
3. `cache_images`: resized images
4. `extract_caption_features`: BGE-M3 caption vectors
5. `reduce_caption_features`: caption vectors reduced to 256-d with PCA
6. `cache_audio`: log-mel spectrograms of the spoken captions

## Training

Each model is trained by a setup in `setups/`. A setup plugs models together. It says where each model starts from, which models are frozen, which pairs are trained against each other with which loss, and what gets reported. To try a new combination, copy a setup file and change it. To train on some classes only, copy a setup file and set its `classes`, e.g. `("CAT", "DOG")`, and its own `output`.

```shell
python3 -m scripts.train image                          # Mouadh's image CNN into the caption space
python3 -m scripts.train image_tune                     # tunes image, on the 7 object classes and 8 epochs (see Tuning)
python3 -m scripts.train speech                         # audio CNN into the same space, from spoken captions only
python3 -m scripts.train search                         # image and speech together: nothing to train, evaluates every search
python3 -m scripts.evaluate <setup>                    # rewrites evaluation.csv from a saved model, without training
```

If a run is stopped, running the same command again resumes it from its last finished epoch.

## Tuning

A setup with `tune` is a tuning setup: `scripts.train` runs [Optuna](https://optuna.org) trials of it instead of one run, and Optuna picks the values. A tuning setup is usually a copy of a setup with `tune` added, and often with fewer classes and epochs so each trial is quicker. `setups/image_tune.py` is one:

```python
SETUP = replace(
    IMAGE,
    output=Path("results/image_tune"),
    classes=("CAT", "DOG", "PIZZA", "CAR", "BUILDING", "PLANE", "COMPUTER"),
    epochs=8,
    tune=Tune(trials=30, space={                       # trials in all
        "image.learning_rate": (1e-4, 1e-2, "log"),   # any number in between, spread over the powers of ten
        "weight_decay": (1e-3, 3.0, "log"),
        "ema_decay": [0.9, 0.99, 0.999],               # one of these
        "image.convs_per_block": (1, 2),               # any int in between
        "image.dropout": (0.0, 0.5),                   # any number in between
    }),
)
```

Each key in `space` is a `Setup` field (`weight_decay`), a field of an encoder (`image.learning_rate`), an option of that encoder's model (`image.dropout`), or a field of a pair (`pairs.0.temperature`). Then:

```shell
python3 -m scripts.train image_tune
```

Each trial is an ordinary run in `results/<setup>/trial_<n>/`, scored by the setup's `select` metric. A trial that falls behind the others at the same epoch is stopped early. The study is kept in `results/<setup>/study.db`, so running the command again after a stop continues it up to `trials`, and the end prints the best trials and their values. Put the values you want to keep into a setup file.

While it tunes, the study is also shown in the browser at the address printed at the start (a free port the system picks, so it changes each run): refresh it to see new trials. It shows each trial's values and curve, how each setting relates to the score, and which settings matter most. To see a study without tuning:

```shell
python3 -m scripts.train <setup> --dashboard
```

## Results

Each setup writes into `results/<setup>/`:

| File | Contents |
|---|---|
| `model.pt` | The best model |
| `evaluation.csv` | The best model's searches on val and on a train subset, with each trained pair's loss |
| `training_metrics.csv` | Every epoch's metrics |
| `training_curves.png` | Those metrics plotted |
| `training_curves_classes.png` | The first search's metrics per class |
| `val_confusion_matrix.png` | Class confusion of the val search |
| `run_config.json` | The setup the model was trained with |
| `checkpoint.pt` | The last epoch, for resuming (not in git) |

The repository includes the trained models, so you only need to train to replace them.

## Search and tools

```shell
python3 -m scripts.search speech                          # hold to talk
python3 -m scripts.search caption                         # type a caption
python3 -m scripts.tools.plot_training [setup ...]        # training curves, and a comparison of several runs
python3 -m scripts.tools.semantic_map image               # captions and images in one 2-D map (or: speech)
python3 -m scripts.tools.speech_evaluate                  # speech -> caption metrics per class
python3 -m scripts.tools.nearest_captions
python3 -m scripts.tools.pca_features
python3 -m scripts.tools.architecture image_cnn           # a model's layers (or: audio_cnn)
```

Each search script and tool names the setup it uses in a constant at the top of the file.

## Make an experiment

Everything you edit is at the top level. `core/` is the machinery and should not need changing.

- **New setup:** copy a file in `setups/` and change it. The options of `Setup`, `Encoder` and `Pair` are documented in `setups/__init__.py`. Train it with `python3 -m scripts.train <file name>`.
- **Tune a setup:** copy it into a new setup file with `tune` added, like `setups/image_tune.py`, and train that with `python3 -m scripts.train <file name>`.
- **Tune a model's shape:** give the model's class arguments, like `image_cnn`'s `channels`, `convs_per_block` and `dropout`, and set them from a setup's `Encoder(options=...)`, by hand or in a `Tune`'s `space`.
- **New model:** add a file to `models/` with an `nn.Module` that returns `EMBEDDING_SIZE`-d vectors. Then add one line to `ARCHITECTURES` in `models/__init__.py` and name it in a setup's `Encoder`.
- **New metric:** compute it in `search_metrics` in `metrics.py` and add a `Metric` for it to `METRICS`, which also says how it is formatted, whether lower is better, and whether it is in the summary. It is then logged, printed, plotted, computed per class and usable as a setup's `select`.
- **New distance:** one function and one `DISTANCES` entry in `metrics.py`, logged as "own" and "other".
- **New augmentation:** a function in `augmentations.py`, named as an `Encoder`'s `augment`.

## Code layout

```text
setups/                    One file per training setup; __init__.py holds the pieces they are made of
models/                    One file per model, and ARCHITECTURES naming them
metrics.py                 Every metric and distance
augmentations.py           Image and speech training augmentations
scripts/
    prepare/               The data steps
    train.py               Trains one setup, or tunes it if it has tune
    evaluate.py            Evaluates a saved setup
    search.py              The search windows, with their image index, microphone and result grid
    tools/                 Diagnostics of trained models and runs
core/                      The machinery
    dataset/               Prepared data files, splits, classes, and how each modality is loaded and encoded
    training/              Setups' models together, batches, the contrastive loss, and the training loop
    runs/                  Results folders, evaluation, metric tables and plots
```
