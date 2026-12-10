"""What differs between images, spoken captions and caption vectors on their way from a Split into an encoder."""

import torch
import torch.nn.functional as F

from data_processing.audio_data import pad
from data_processing.augment import resize


class Modality:
    # One input per metadata row (a recording, or the caption it is a reading of), else one per image.
    per_row = True
    # Convolutions run faster on CUDA with the encoder's weights in channels_last.
    channels_last = False

    def load(self, data, indices):
        # The raw inputs at indices of a data_processing.dataset.Split.
        raise NotImplementedError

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

    def to(self, inputs, device):
        return tuple(value.to(device) for value in inputs)

    def encode(self, encoder, inputs, training):
        return encoder(*inputs).float()

    def eval_order(self, data, indices):
        # Shortest clips first, so a batch holds clips of about one length and little padding is processed.
        return torch.from_numpy(data.clip_lengths(indices)).argsort()


class Text(Modality):
    def load(self, data, indices):
        # The stored caption vectors.
        return data.captions[indices]


# Keyed as the encoders of a training.setup.Setup.
MODALITIES = {"image": Image(), "audio": Audio(), "text": Text()}
