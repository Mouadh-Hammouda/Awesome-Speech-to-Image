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

Run all commands from the repository root. Skip downloading and metadata preparation when the dataset is already ready.

```shell
python3 data_processing/download_raw_dataset.py  # images and audio into data/raw/
python3 data_processing/generate_metadata.py     # data/{train,val}_meta.csv
```

With the dataset already present, run only `generate_metadata.py` to expand `data/train_meta.csv` to 55,000 photos with two captions each. It downloads missing training JPEGs and keeps the existing validation CSV. Then regenerate the PCA and caption vectors with the caption encoder before starting a fresh training run.

## Run

```shell
source .venv/bin/activate
python3 models/caption_text_encoder.py
python3 training/train_image_to_caption.py
python3 retrieval/search_images_by_caption.py
python3 tools/debugging.py
python3 tools/semantic_map.py
```

Each run of the caption encoder encodes train and validation captions from the CSVs with BGE-M3. It fits PCA on the training vectors, applies it to both splits, and writes `data/{train,val}_bge_m3_{EMBEDDING_SIZE}.npy` in CSV row order. It saves the transform in `data/bge_m3_pca_{EMBEDDING_SIZE}.pt` for encoding search queries. Each CNN checkpoint includes its fitted PCA parameters.

After each epoch, the trainer measures text-to-image Recall@1/5/10, cosine similarity, cosine distance, and Manhattan distance on the full validation split and on a fixed sample of training photos. The training sample uses the validation gallery size or all available training photos if the training split is smaller. Each embedding metric compares matched pairs (each caption with its source image) and mismatched pairs (each caption with the other images in its gallery). Higher cosine similarity and lower distances mean closer embeddings. Training uses caption-to-image cross-entropy and Adam with cosine decay from `0.001` to `0.00001`. The trainer logs the rate used each epoch and saves the model with the highest validation Recall@10.

Each new training run creates and prints a `results/training_<UTC timestamp>/` directory. That directory holds the best `model.pt` and the latest `checkpoint.pt`. Pass the printed path to `--resume` to continue a run with the same `TRAIN_CLASSES` setting. The learning rate is calculated from the next epoch and the configured total number of epochs.

The run directory contains `run_config.json` with the architecture, trainable parameter count, training settings, and dataset sizes. Each completed epoch updates `checkpoint.pt`, `loss_history.csv` and `metric_history.csv`. The loss CSV includes the in-batch training loss, the loss on the fixed training evaluation gallery, and validation gallery loss. The metrics CSV also records the learning rate, training and evaluation times in seconds, and cumulative measured epoch time (excluding data loading and file exports). On completion, the trainer exports `loss_curves.png`, `recall_curves.png`, and `embedding_metric_curves.png`. Resuming a run carries forward the recorded histories and updates `run_config.json` with the current settings.

```shell
python3 training/train_image_to_caption.py --resume results/training_2026-12-10_14-30-00-123456
```

The CNN uses a 1×1 projection input. The default 24 epochs give 5,160 optimizer updates with 55,000 training photos and batch size 256. Search can load the earlier 2×2 models. Train the 1×1 model in a fresh run.

### Optuna studies

Run a study from the repository root with the prepared images and caption embeddings.

```shell
python3 -m pip install optuna
python3 training/optimize_cnn_depth.py --study dropout
python3 training/optimize_cnn_depth.py --study temperature
python3 training/optimize_cnn_depth.py --study depth
```

The temperature study trains six-block CNNs at `0.02`, `0.03`, `0.05` (baseline), `0.08` and `0.12`. The trial temperature scales training and gallery losses. Resuming a training checkpoint restores its temperature. The depth study trains seven (baseline), six, five and four blocks at the default temperature. Depth is the default when you omit `--study`.

The dropout study trains six-block CNNs at temperature `0.05` with dropout probabilities `0.0`, `0.10` and `0.20` before the final linear projection. Each probability runs with seeds 53, 54 and 55 for nine trials total. Within each seed, all three trials use the same initial weights, batch order, crops and flips. The script prints peak validation Recall@10 and the change from zero dropout for each seed, followed by means across the three seeds. Use the fresh seed-53 run for the next experiment.

Each trial uses the ordinary trainer with batch size 256 and 24 epochs. It writes the usual files in its own timestamped folder under `results/`. The run configuration and checkpoint record the seed and dropout probability. Optuna keeps the study in memory. The depth and temperature studies use seed 53, train their own baselines and print the best setting.

The semantic map projects the val images and their captions into one 2-D plot (t-SNE or PCA), coloured by class, and saves it next to the model as `val_semantic_map.png`. Hovering a point shows its image and caption. The model, classes shown, projection method, and class-vote threshold are constants at the top of `tools/semantic_map.py`.

To print the image CNN architecture, run `python3 models/image_cnn.py`.

Caption classes are defined in `common.py`: `CAT`, `DOG`, `PIZZA`, `CAR`, `BUILDING`, `PLANE`, `COMPUTER` (PCs and laptops), and `PEOPLE`. Filtering matches whole caption words and keeps every caption of a matching image. Diagnostic labels use the first matching class in that order, with `OTHER` for unmatched images.

Choose a training subset with `TRAIN_CLASSES` in `common.py`. Use `None` to train on all images. Subset runs use paths such as `results/cat_dog/training_<UTC timestamp>/`. Search and diagnostics open the newest run with a `model.pt` for the configured subset, including runs saved under the previous directory layout.

## Code layout

```text
common.py                         Shared settings, paths, and helpers
models/
    image_cnn.py                  Complete image CNN definition
    caption_text_encoder.py       BGE-M3, PCA fitting, and caption encoding
data_processing/
    caption_data.py               Caption vectors, dataset, and image transforms
    download_raw_dataset.py       Dataset downloader
    generate_metadata.py          Metadata preparation
training/
    train_image_to_caption.py     Training, validation, and checkpoint resume
retrieval/
    caption_retrieval.py          Model loading and image embedding cache
    search_images_by_caption.py   Caption search interface
tools/
    debugging.py                  Diagnostic plots and confusion matrix
    semantic_map.py               2-D map of images and captions, coloured by class
```

Dataset files remain in `data/`, and model checkpoints remain in `results/`.
