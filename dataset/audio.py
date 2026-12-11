"""Log-mel spectrograms of speech: extraction, padding into batches, and augmentation."""

import torch
import torch.nn.functional as F
import torchaudio

# Log-mel speech: 25 ms windows every 10 ms, clips cut at 10 s.
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
MAX_FRAMES = 1000

# Random speed change of up to this share in training.
SPEED = 0.1
# SpecAugment: number and width of the blanked bands.
FREQUENCY_MASKS, FREQUENCY_WIDTH = 2, 12
TIME_MASKS, TIME_WIDTH = 2, 40

mel_spectrogram = torchaudio.transforms.MelSpectrogram(SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, f_min=20, f_max=7600)


def log_mel(samples):
    # Mono waveform at SAMPLE_RATE -> (frames, N_MELS) float16 log-mel, cut to MAX_FRAMES. Used for the cache and for live speech.
    return torch.log(mel_spectrogram(samples) + 1e-6).T[:MAX_FRAMES].half()


def pad(clips):
    # (batch, N_MELS, longest) with zeros after each clip's end, and the clips' lengths.
    lengths = torch.tensor([len(clip) for clip in clips])
    mels = torch.zeros(len(clips), N_MELS, int(lengths.max()), dtype=torch.float16)
    for index, clip in enumerate(clips):
        mels[index, :, :len(clip)] = clip.T
    return mels, lengths


def change_speed(mels, lengths, speed=SPEED):
    # Stretches each clip of a padded batch in time by its own random factor, then pads the batch again.
    factors = torch.empty(len(lengths)).uniform_(1 - speed, 1 + speed)
    new_lengths = (lengths.cpu() / factors).round().long().clamp(min=8)
    stretched = torch.zeros(len(mels), N_MELS, int(new_lengths.max()), device=mels.device)
    for index, (length, new_length) in enumerate(zip(lengths.tolist(), new_lengths.tolist())):
        stretched[index, :, :new_length] = F.interpolate(mels[index:index + 1, :, :length].float(), size=new_length, mode="linear", align_corners=False)[0]
    return stretched, new_lengths.to(mels.device)


def random_bands(size, extents, count, max_width):
    # (batch, size) booleans with `count` random bands per row, each inside that row's first `extents` positions.
    batch, device = len(extents), extents.device
    positions = torch.arange(size, device=device)[None]
    bands = torch.zeros(batch, size, dtype=torch.bool, device=device)
    limit = (extents // 5).clamp(max=max_width)
    for _ in range(count):
        width = (torch.rand(batch, device=device) * (limit + 1)).long()
        start = (torch.rand(batch, device=device) * (extents - width)).long()
        bands |= (positions >= start[:, None]) & (positions < (start + width)[:, None])
    return bands


def spec_augment(mels, lengths):
    # Blanks random frequency and time bands of a padded batch with each clip's mean.
    mels = mels.float()
    steps = mels.shape[-1]
    valid = torch.arange(steps, device=mels.device)[None] < lengths[:, None]
    mean = (mels * valid[:, None]).sum(dim=(1, 2)) / (lengths * N_MELS)
    frequency = random_bands(N_MELS, torch.full_like(lengths, N_MELS), FREQUENCY_MASKS, FREQUENCY_WIDTH)
    time = random_bands(steps, lengths, TIME_MASKS, TIME_WIDTH)
    return torch.where(frequency[:, :, None] | time[:, None, :], mean[:, None, None], mels)


def augment_speech(inputs):
    # A training batch's (mels, lengths) on the device: random speed change, then SpecAugment.
    mels, lengths = change_speed(*inputs)
    return spec_augment(mels, lengths), lengths
