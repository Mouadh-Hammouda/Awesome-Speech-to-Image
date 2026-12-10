"""Live speech from the microphone, turned into what a trained audio encoder takes."""

import numpy as np
import sounddevice
import torch
import torchaudio

from common import SAMPLE_RATE
from data_processing.audio_data import log_mel, pad

# Frames quieter than this share of the loudest one are trimmed from both ends of a recording.
SILENCE_THRESHOLD = 0.05
SILENCE_FRAME_SECONDS = 0.02


def trim_silence(audio):
    # The recording starts before and ends after the speech, while the button is held.
    frame = int(SILENCE_FRAME_SECONDS * SAMPLE_RATE)
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)
    if len(frames) == 0:
        return audio
    loudness = frames.pow(2).mean(dim=1).sqrt()
    loud = (loudness > SILENCE_THRESHOLD * loudness.max()).nonzero().flatten()
    return audio[loud[0] * frame:(loud[-1] + 1) * frame]


@torch.no_grad()
def embed_speech(model, audio):
    # A mono waveform at SAMPLE_RATE -> its unit embedding, with the same log-mel the model was trained on.
    return model.embed("audio", pad([log_mel(audio.float())]))[0]


class Recorder:
    def __init__(self):
        self.sample_rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
        self.chunks = []
        self.stream = None

    def start(self):
        self.chunks = []
        self.stream = sounddevice.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32", callback=lambda data, *_: self.chunks.append(data.copy()))
        self.stream.start()

    def stop(self):
        # Returns the mono recording at SAMPLE_RATE.
        self.stream.stop()
        self.stream.close()
        self.stream = None
        if not self.chunks:
            return torch.zeros(0)
        audio = torch.from_numpy(np.concatenate(self.chunks)[:, 0])
        return torchaudio.functional.resample(audio, self.sample_rate, SAMPLE_RATE)
