"""Every encoder architecture, by the name a setup's Encoder refers to it with. A new model is one file here and one line in ARCHITECTURES."""

from models.audio_cnn import AudioEncoderCNN
from models.bge_m3 import CaptionVectors
from models.image_cnn import ImageEncoderCNN4

ARCHITECTURES = {
    "image_cnn": ImageEncoderCNN4,
    "audio_cnn": AudioEncoderCNN,
    "bge_m3": CaptionVectors,
}


def build_encoder(architecture, options=None):
    return ARCHITECTURES[architecture](**(options or {}))

