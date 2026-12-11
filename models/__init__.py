"""Every encoder architecture, by the name a setup's Encoder refers to it with. A new model is one file here and one line in ARCHITECTURES."""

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


def build_encoder(architecture, options=None):
    return ARCHITECTURES[architecture](**(options or {}))

