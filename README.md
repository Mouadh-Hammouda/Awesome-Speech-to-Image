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

Each model is trained by a setup in `setups/`. A setup plugs models together. It says where each model starts from, which models are frozen, which pairs are trained against each other with which loss, and what gets reported. To try a new combination, copy a setup file and change it.

```shell
python3 -m scripts.train image_to_caption                    # plain image CNN into the caption space
python3 -m scripts.train speech_to_caption                   # audio CNN into the same space, from spoken captions only
python3 -m scripts.train speech_to_image                     # the two above together: nothing to train, evaluates every search
python3 -m scripts.train speech_to_image_tuned               # the audio CNN fine-tuned against the frozen image CNN
python3 -m scripts.train image_resnet                        # residual image CNN, trained like image_to_caption
python3 -m scripts.train image_to_caption --classes CAT DOG  # on cat and dog images only, saved under cat_dog/
python3 -m scripts.evaluate <setup>                          # rewrites evaluation.csv from a saved model, without training
```

If a run is stopped, running the same command again resumes it from its last finished epoch.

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
python3 -m scripts.tools.compare_runs                     # every run and its best val result
python3 -m scripts.tools.semantic_map image               # captions and images in one 2-D map (or: speech)
python3 -m scripts.tools.speech_evaluate                  # speech -> caption metrics per class
python3 -m scripts.tools.nearest_captions
python3 -m scripts.tools.image_debugging
python3 -m scripts.tools.pca_features
python3 -m scripts.tools.architecture plain_cnn           # a model's layers (or: image_resnet, audio_cnn)
```

Each search script and tool names the setup it uses in a constant at the top of the file.

## Code layout

```text
models/                    One file per model
    plain_cnn.py           Image CNN
    image_resnet.py        Residual image CNN
    audio_cnn.py           Audio CNN
    bge_m3.py              Frozen BGE-M3 caption encoder, and its stored vectors as a setup's text model
dataset/
    layout.py              Every prepared data file and the steps that make it
    split.py               One split: images, caption vectors and spoken captions, loaded on first use
    classes.py             The classes, and the classes of an image from its captions
    audio.py               Log-mel extraction, padding and speech augmentation
    images.py              Image resizing and augmentation
    modality.py            How each modality is loaded, prepared and encoded
training/
    setup.py               Encoder, Pair and Setup: the pieces a setup is made of
    model.py               A setup's models together, and loading a setup by name
    batches.py             An epoch's batches
    losses.py              Contrastive loss with a learnable temperature
    trainer.py             Training loop, model selection, logging, checkpoint resume
runs/
    run.py                 A run's results folder, and the trained model loaded from it
    metrics.py             Every metric, declared once: add one there and it is logged, printed, plotted and selectable, overall and per class
    evaluation.py          Scoring a search and computing the metrics over its queries
    plots.py               Training curves and confusion matrices
search/                    Image index, microphone and result grid of the search windows
setups/                    One file per setup
scripts/
    prepare/               The data steps
    train.py               Trains one setup
    evaluate.py            Evaluates a saved setup
    search.py              The search windows
    tools/                 Diagnostics of trained models and runs
```
