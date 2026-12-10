"""The contrastive loss of a training pair, and its learnable temperature."""

import math

import torch
import torch.nn as nn

# A learned temperature is never allowed below this.
MIN_TEMPERATURE = 0.01


class LearnableTemperature(nn.Module):
    # Learned as a log, so it stays positive and moves by a similar factor at any size, as in CLIP.
    def __init__(self, initial):
        super().__init__()
        self.log_inverse = nn.Parameter(torch.tensor(math.log(1 / initial)))

    def forward(self):
        return 1 / self.log_inverse.exp()

    @torch.no_grad()
    def clamp_(self):
        # Called after every optimiser step.
        self.log_inverse.clamp_(max=math.log(1 / MIN_TEMPERATURE))


def positives(first_keys, second_keys):
    # Keys are (images, rows) of a batch's inputs, rows None for images. Returns which pairs are positive, and which
    # are left out: other rows of the same image, which are neither the positive nor a fair negative.
    (first_images, first_rows), (second_images, second_rows) = first_keys, second_keys
    same_image = first_images[:, None] == second_images[None]
    if first_rows is None or second_rows is None:
        return same_image, torch.zeros_like(same_image)
    positive = first_rows[:, None] == second_rows[None]
    return positive, same_image & ~positive


def one_way(scores, positive, left_out):
    # Cross-entropy of each row picking its positives (several are pooled) among everything not left out.
    scores = scores.masked_fill(left_out, float("-inf"))
    return (scores.logsumexp(dim=1) - scores.masked_fill(~positive, float("-inf")).logsumexp(dim=1)).mean()


def contrastive(first, second, first_keys, second_keys, temperature, symmetric=True, cosine_weight=0.0):
    cosines = first.float() @ second.float().T
    positive, left_out = positives(first_keys, second_keys)
    loss = one_way(cosines / temperature, positive, left_out)
    if symmetric:
        loss = (loss + one_way(cosines.T / temperature, positive.T, left_out.T)) / 2
    if cosine_weight:
        loss = loss + cosine_weight * (1 - (cosines * positive).sum(dim=1) / positive.sum(dim=1)).mean()
    return loss
