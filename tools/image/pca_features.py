import sys
from pathlib import Path

# Allow direct execution from the repository root: python3 tools/image/pca_features.py.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import IMAGE_SIZE
from training.model import device
from training.run import load_trained

# The training setup whose image encoder to look inside.
MODEL_SETUP = "image_to_caption"
PATHS = ["data/raw/test/000000506933.jpg", "data/raw/test/000000437205.jpg", "data/raw/test/000000395343.jpg"]
# How many of the encoder's layers to run before taking the features: the end of each block of the plain CNN.
LAYERS = [6, 13, 20, 27]


@torch.no_grad()
def pca_on_image(cnn, path, layers):
    # The top three principal components of each layer's features, shown as red, green, and blue.
    image = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).to(device)

    pca_images = []
    for layer in layers:
        features = cnn.layers[:layer](pixels.float() / 255)[0].cpu()

        channels, height, width = features.shape
        vectors = features.reshape(channels, -1).T

        centred = vectors - vectors.mean(dim=0)
        covariance = centred.T @ centred / (centred.shape[0] - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        indices = torch.argsort(eigenvalues, descending=True)
        eigenvectors = eigenvectors[:, indices]

        top3 = eigenvectors[:, :3]
        rgb = centred @ top3
        rgb = (rgb - rgb.min(0).values) / (rgb.max(0).values - rgb.min(0).values)

        pca_image = rgb.reshape(height, width, 3).permute(2, 0, 1).unsqueeze(0)
        pca_image = F.interpolate(pca_image, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear")
        pca_image = pca_image[0].permute(1, 2, 0).clamp(0, 1).numpy()
        pca_images.append(pca_image)

    return image, pca_images


def main():
    cnn = load_trained(MODEL_SETUP).encoders["image"]
    _, axes = plt.subplots(len(PATHS), len(LAYERS) + 1)
    for row, path in zip(axes, PATHS):
        image, pca_images = pca_on_image(cnn, path, LAYERS)
        row[0].imshow(image)
        for axis, pca_image in zip(row[1:], pca_images):
            axis.imshow(pca_image)
    plt.show()


if __name__ == "__main__":
    main()
