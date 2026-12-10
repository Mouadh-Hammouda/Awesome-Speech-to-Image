"""Every encoder architecture, by the name a training setup refers to it with."""

from models.audio_cnn import AudioEncoderCNN
from models.caption_text_encoder import CaptionVectors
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
