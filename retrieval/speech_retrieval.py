import torch

from common import EMBEDDING_SIZE, get_device, speech_model_file
from data_processing.audio_data import pad
from models.audio_cnn import AudioEncoderCNN

BATCH_SIZE = 128

device = get_device()


def load_audio_encoder():
    # The best saved audio CNN, ready for search.
    checkpoint = torch.load(speech_model_file(), map_location=device)
    model = AudioEncoderCNN()
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def embed_clips(model, clips):
    # Unit vectors of (frames, N_MELS) clips, in the clips' order; batched by length so little padding is processed.
    model.eval()
    order = sorted(range(len(clips)), key=lambda index: len(clips[index]))
    embeddings = torch.empty(len(clips), EMBEDDING_SIZE, device=device)
    for start in range(0, len(order), BATCH_SIZE):
        chosen = order[start:start + BATCH_SIZE]
        mels, lengths = pad([clips[index] for index in chosen])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            embeddings[torch.tensor(chosen, device=device)] = model(mels.to(device), lengths.to(device)).float()
    return embeddings
