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
python3 data_processing/cache_images.py               # resized images -> data/features/{split}_images_224.npy
python3 data_processing/extract_caption_features.py   # BGE-M3 caption vectors -> data/features/{split}_text.npy
python3 data_processing/reduce_caption_features.py    # PCA to 256 numbers -> data/features/{split}_text_256.npy
```

- 22,047 train and 2,011 val images, about 5 captions each (110,000 and 10,000).
- Caption vectors are centred with the train mean and reduced with a PCA fitted on train (`caption_mean.npy`, `caption_pca_256.npy`). Rerun the reduction, then retrain, whenever the BGE-M3 vectors change.

## The model

- **Caption space:** frozen [BGE-M3](https://huggingface.co/BAAI/bge-m3) caption vectors (1024-d), reduced to 256-d by PCA. Never trained here.
- **Image CNN** (`models/image_cnn.py`): 4 blocks of 2 × (conv 3×3, batch norm, ReLU) and max pooling, channels 32/64/256/512, average pooling, then an MLP head (512 → 1024, batch norm, ReLU, dropout 0.5 → 256). 5,136,544 parameters, 128 × 128 input, trained from scratch.
- **Loss:** each caption must pick its own image out of the batch (cross-entropy over cosine similarities with a learned temperature). Batches of 256 images with all their captions.
- **Training:** strong augmentation, weight decay 1.0, an EMA of the weights is evaluated and saved. Settings are constants at the top of `common.py`, `models/image_cnn.py`, `training/train_image_to_caption.py` and `data_processing/augment.py`.
- **Result:** val caption → image R@1 15.73, R@10 56.83 (`plain_cnn_wide_2conv_mlp`).

## Run

```shell
source .venv/bin/activate
python3 training/train_image_to_caption.py
python3 tools/image/compare_runs.py
python3 retrieval/search_images_by_caption.py
python3 tools/image/debugging.py
python3 tools/image/semantic_map.py
python3 tools/image/plot_training.py
```

- The best epoch by val `t2i R@1` is saved as `results/image_to_caption/model.pt`, the model search and the tools read. Training resumes from `checkpoint.pt` next to it.
- `--name NAME` trains into `results/image_to_caption_NAME/`. To use a run for search, copy its folder to `results/image_to_caption/`.
- One-run options: `--weight-decay`, `--image-size`, `--symmetric` (also image → caption), `--convs-per-block` (default 2), `--head linear|mlp` (default mlp).
- Every run folder has a `run_config.json` (architecture, settings, best val result), `training_metrics.csv`, `training_curves.png` and `val_confusion_matrix.png`. `compare_runs.py` lists all runs in one table.
- Search ranks images by plain cosine similarity, exactly as in val evaluation.

## ResNet-style CNN

- `--arch resnet` (`ResNetEncoder` in `models/image_cnn.py`): a stem and 4 stages of 2 residual blocks, widths 80/160/320/640, drop path 0.1, in the same 256-d space and recipe as the plain CNN.
- `--head mlp` gives it the MLP head, `--imagenet-scaling` scales the input with the ImageNet mean and std, and `--checkpoint-blocks` reruns each block in the backward pass (needed for 224 px on a 4 GB GPU).
- `resnet_128px_256d` (128 px, linear head, 17.59M parameters): val R@1 13.18, level with the plain CNN with a linear head (13.74).

```shell
python3 training/train_image_to_caption.py --name resnet_128px_256d --arch resnet --head linear
python3 training/train_image_to_caption.py --name resnet_224px_256d --arch resnet --image-size 224 --head mlp --imagenet-scaling --checkpoint-blocks
```

## Metrics

- `t2i` caption → image, `i2t` image → caption: Recall@1/5/10; `t2i` also MRR and median rank.
- `class P@10` / `lift@10`: share of a class's captions' top-10 images with that class, and that share over chance. Classes (`common.py`) are for diagnostics only, never training.
- `pos cos` / `neg cos`: mean cosine of matching and non-matching pairs. `image effective rank`: embedding dimensions in use (near 1 = collapse).
- Train recall on 2,000 train images is logged next to val, to show overfitting.

## Code layout

```text
common.py                              Shared settings, paths, and helpers
models/
    image_cnn.py                       Image CNN definition
    caption_text_encoder.py            The frozen BGE-M3 caption encoder
data_processing/
    download_raw_dataset.py            Dataset downloader
    generate_metadata.py               Metadata preparation
    cache_images.py                    Resizes the images once into one array per split
    extract_caption_features.py        Encodes the captions once with BGE-M3
    reduce_caption_features.py         Reduces the caption vectors to 256-d with PCA
    caption_data.py                    Cached images and caption vectors of a split
    augment.py                         Image resizing, and augmentation for training
training/
    train_image_to_caption.py          Training, validation, and checkpoint resume
    metrics.py                         Retrieval metrics
    console.py                         What training shows in the terminal
retrieval/
    caption_retrieval.py               Model loading and image embedding cache
    search_images_by_caption.py        Caption search interface
    result_grid.py                     Result grid of the search window
tools/image/
    compare_runs.py                    Every run with its architecture, settings, and best val recall
    debugging.py                       Diagnostic plots and confusion matrix
    semantic_map.py                    2-D maps of images and captions, coloured by class
    plot_training.py                   Training curves of one run, or several runs overlaid
```

Dataset files stay in `data/`, model checkpoints in `results/`.
