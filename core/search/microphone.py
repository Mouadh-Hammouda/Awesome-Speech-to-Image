"""Live speech from the microphone, trimmed to the speech; Model.embed_query("audio", ...) embeds it."""

import numpy as np
import sounddevice
import torch
import torchaudio

from core.dataset.audio import SAMPLE_RATE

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
