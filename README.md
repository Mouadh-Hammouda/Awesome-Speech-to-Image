# Speech to Image

Find images by speaking. An image CNN and an audio CNN are each trained into the same caption embedding space, so speech can retrieve images without the audio model ever seeing one.

## Setup

```shell
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m scripts.prepare     # download and prepare the data
```

## Usage

```shell
python3 -m scripts.train image     # train the image CNN
python3 -m scripts.train speech    # train the audio CNN
python3 -m scripts.train search    # evaluate speech → image search

python3 -m scripts.search speech   # search by voice
python3 -m scripts.search caption  # search by typed caption
```

Trained models are included, so you can search without training. Each run is defined by a file in `setups/`, and its outputs go to `results/<setup>/`.
