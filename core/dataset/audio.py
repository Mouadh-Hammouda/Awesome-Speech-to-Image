"""Log-mel spectrograms of speech: extraction and padding into batches."""

import torch
import torch.nn.functional as F
import torchaudio

# Log-mel speech: 25 ms windows every 10 ms, clips cut at 10 s.
SAMPLE_RATE = 16000
N_MELS = 80
N_FFT = 400
HOP_LENGTH = 160
MAX_FRAMES = 1000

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
