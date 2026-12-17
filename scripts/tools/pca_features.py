import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from core.dataset.images import IMAGE_SIZE
from core.training.model import device
from core.runs.run import load_trained

# The training setup whose image encoder to look inside.
MODEL_SETUP = "image"
PATHS = ["data/raw/test/000000506933.jpg", "data/raw/test/000000437205.jpg", "data/raw/test/000000395343.jpg"]


@torch.no_grad()
def pca_on_image(cnn, path, layers):
    # The top three principal components of each layer's features, shown as red, green, and blue.
    image = Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).unsqueeze(0).to(device)

    pca_images = []
    for layer in layers:
        features = cnn.layers[:layer](pixels.float() / 127.5 - 1)[0].cpu()  # scaled as image_cnn's forward does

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
    cnn = load_trained(MODEL_SETUP).model.encoders["image"]
    # The features are taken at the end of each block, just after its max pool.
    layers = [index + 1 for index, layer in enumerate(cnn.layers) if isinstance(layer, torch.nn.MaxPool2d)]
    _, axes = plt.subplots(len(PATHS), len(layers) + 1)
    for row, path in zip(axes, PATHS):
        image, pca_images = pca_on_image(cnn, path, layers)
        row[0].imshow(image)
        for axis, pca_image in zip(row[1:], pca_images):
            axis.imshow(pca_image)
    plt.show()


if __name__ == "__main__":
    main()
