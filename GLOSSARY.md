# Speech-to-Image Retrieval

Finding images from spoken or typed descriptions, by training encoders of images, speech and captions into one shared embedding space.

## Language

### Data

**Split**:
One part of the prepared dataset (train or val), optionally restricted to images of some classes, with its images, rows, caption vectors and spoken captions.
_Avoid_: dataset, fold

**Row**:
One line of a split's metadata: a spoken recording and the caption it is a reading of, belonging to one image.
_Avoid_: sample, pair, caption (when the recording is meant)

**Prepared data layout**:
The fixed names of every prepared data file under one data root, shared by the data steps that write them and the Split that reads them.
_Avoid_: paths, file config

**Data step**:
One script of the data preparation that writes some prepared data files; a missing file names the step that writes it.

**Class**:
A coarse category of an image (CAT, DOG, PIZZA, ...), read from the words of its captions, used for diagnostics and for training on some images only.
_Avoid_: label, category

### Modalities

**Modality**:
A kind of input with its own encoder: image, audio (speech) or text (caption vectors).
_Avoid_: input type, domain

**Per-row modality**:
A modality with one input per row (audio and text), as opposed to one per image.

**Live query**:
A raw query given at search time, a recorded waveform or a typed caption, rather than an input stored in a Split.
_Avoid_: user input, prompt

### Training

**Setup**:
The full description of one trained model: its encoders, the pairs trained towards each other, the searches evaluated, and the training settings.
_Avoid_: config, experiment

**Pair**:
Two modalities trained towards each other with a contrastive loss.

**Batch**:
The images and rows sampled together for one training step, in one of the setup's batch kinds (images, images with all rows, rows).
_Avoid_: minibatch

**Own target**:
The target that counts as a correct match for a query: the exact row when both sides are per-row modalities, else the query's image. Other rows of the same image are left out of the loss.
_Avoid_: positive, ground truth, label

**Search**:
A query modality looked up against a target modality on a Split (e.g. audio->image), scored by where each query's own target ranks.
_Avoid_: retrieval task, direction

### Runs and results

**Run**:
One setup trained on one choice of classes, and the results folder that holds its weights, checkpoint, config and metrics.
_Avoid_: experiment, job

**Results**:
What a run's folder says when read back: the per-epoch history of every search's metrics and the best epoch.
_Avoid_: logs, metrics file

**Trained model**:
A setup's encoders loaded from a run, ready for search, which hands out a split's cached embeddings and where its outputs go.
_Avoid_: checkpoint, loaded model

**Image index**:
The images of a split as a trained model's image encoder sees them, ranked against a query embedding.
_Avoid_: gallery, database
