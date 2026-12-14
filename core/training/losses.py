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


def one_way(scores, positive, left_out):
    # Cross-entropy of each row picking its positives (several are pooled) among everything not left out.
    scores = scores.masked_fill(left_out, float("-inf"))
    return (scores.logsumexp(dim=1) - scores.masked_fill(~positive, float("-inf")).logsumexp(dim=1)).mean()


def contrastive(first, second, owner, temperature, pair):
    # The loss of a setups.Pair; owner (a batches.Owner) says which second inputs are each first input's own, and which are left out.
    cosines = first.float() @ second.float().T
    positive, left_out = owner.own(), owner.left_out()
    loss = one_way(cosines / temperature, positive, left_out)
    if pair.symmetric:
        loss = (loss + one_way(cosines.T / temperature, positive.T, left_out.T)) / 2
    if pair.cosine_weight:
        loss = loss + pair.cosine_weight * (1 - (cosines * positive).sum(dim=1) / positive.sum(dim=1)).mean()
    return loss
