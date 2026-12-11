"""Prints a model's layers, output shapes and parameter counts: python3 -m scripts.tools.architecture plain_cnn"""

import argparse

import torch
import torch.nn as nn
from torchsummary import summary

from core.dataset.audio import N_MELS
from core.dataset.images import IMAGE_SIZE
from models.audio_cnn import AudioEncoderCNN
from models.image_resnet import ImageEncoderResNet
from models.plain_cnn import ImageEncoderCNN

# 300 frames = about 3 s of speech.
AUDIO_FRAMES = 300


class OneInput(nn.Module):
    # summary passes one input, so the audio CNN's clip lengths are filled in here.
    def __init__(self):
        super().__init__()
        self.model = AudioEncoderCNN()

    def forward(self, mels):
        return self.model(mels, torch.full((len(mels),), mels.shape[-1]))


MODELS = {
    "plain_cnn": lambda: (ImageEncoderCNN(), (3, IMAGE_SIZE, IMAGE_SIZE)),
    "image_resnet": lambda: (ImageEncoderResNet(), (3, IMAGE_SIZE, IMAGE_SIZE)),
    "audio_cnn": lambda: (OneInput(), (N_MELS, AUDIO_FRAMES)),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(MODELS))
    model, input_size = MODELS[parser.parse_args().model]()
    summary(model, input_size, device="cpu")


if __name__ == "__main__":
    main()
