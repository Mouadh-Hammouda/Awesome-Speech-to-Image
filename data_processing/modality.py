"""What differs between images, spoken captions and caption vectors on their way from a Split, or a live query, into an encoder."""

import torch
import torch.nn.functional as F

from common import get_device
from data_processing.audio_data import log_mel, pad
from data_processing.augment import resize
from models.caption_text_encoder import CaptionTextEncoder


class Modality:
    # One input per metadata row (a recording, or the caption it is a reading of), else one per image.
    per_row = True
    # Convolutions run faster on CUDA with the encoder's weights in channels_last.
    channels_last = False

    def load(self, data, indices):
        # The raw inputs at indices of a data_processing.dataset.Split.
        raise NotImplementedError

    def query(self, raw):
        # One live query as a batch of one, in the form load gives.
        raise NotImplementedError(f"{type(self).__name__} takes no live queries")

    def to(self, inputs, device):
        return inputs.to(device)

    def prepare(self, inputs):
        # For evaluation, and for training without the Encoder's augment.
        return inputs

    def encode(self, encoder, inputs, training):
        return encoder(inputs).float()

    def eval_order(self, data, indices):
        # The order in which the inputs at indices are embedded outside training.
        return torch.arange(len(indices))


class Image(Modality):
    per_row = False
    channels_last = True

    def load(self, data, indices):
        return data.load_images(indices)

    def prepare(self, inputs):
        return resize(inputs)

    def encode(self, encoder, inputs, training):
        # Outside training an image is embedded together with its mirror image.
        if training:
            return encoder(inputs).float()
        return F.normalize(encoder(inputs).float() + encoder(inputs.flip(-1)).float(), dim=-1)


class Audio(Modality):
    def load(self, data, indices):
        # Padded (mels, lengths).
        return pad(data.clips(indices))

    def query(self, raw):
        # A mono waveform at SAMPLE_RATE, with the same log-mel as the stored clips.
        return pad([log_mel(raw.float())])

    def to(self, inputs, device):
        return tuple(value.to(device) for value in inputs)

    def encode(self, encoder, inputs, training):
        return encoder(*inputs).float()

    def eval_order(self, data, indices):
        # Shortest clips first, so a batch holds clips of about one length and little padding is processed.
        return torch.from_numpy(data.clip_lengths(indices)).argsort()


class Text(Modality):
    def __init__(self, caption_encoder=None):
        # A models.caption_text_encoder.CaptionTextEncoder, built on the first query so training never loads BGE-M3.
        self.caption_encoder = caption_encoder

    def load(self, data, indices):
        # The stored caption vectors.
        return data.captions[indices]

    def query(self, raw):
        # A typed caption, made into a vector the way the stored ones were.
        if self.caption_encoder is None:
            self.caption_encoder = CaptionTextEncoder(get_device())
        return self.caption_encoder.embed([raw])


# Keyed as the encoders of a training.setup.Setup.
MODALITIES = {"image": Image(), "audio": Audio(), "text": Text()}
