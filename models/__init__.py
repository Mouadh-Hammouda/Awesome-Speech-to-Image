"""Every encoder architecture, by the name a training setup refers to it with, and the device they run on."""

import torch

from models.audio_cnn import AudioEncoderCNN
from models.bge_m3 import CaptionVectors
from models.image_resnet import ImageEncoderResNet
from models.plain_cnn import ImageEncoderCNN

ARCHITECTURES = {
    "plain_cnn": ImageEncoderCNN,
    "image_resnet": ImageEncoderResNet,
    "audio_cnn": AudioEncoderCNN,
    "bge_m3": CaptionVectors,
}


def build_encoder(architecture):
    return ARCHITECTURES[architecture]()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
