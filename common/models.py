"""Models: ResNet-18 feature extractor G_f, tumour classifier G_y, and DANN's
gradient reversal layer + domain classifier G_d."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class Featurizer(nn.Module):
    """G_f: ResNet-18 trunk, outputs a 512-d feature vector.

    Its state_dict is the hand-off format with SimCLR: a SimCLR encoder saved as
    `Featurizer().state_dict()` can be loaded with --init-featurizer.
    """

    out_dim = 512

    def __init__(self, imagenet_init: bool = False):
        super().__init__()
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if imagenet_init else None)
        net.fc = nn.Identity()
        self.net = net

    def forward(self, x):
        return self.net(x)


class _GradReverse(torch.autograd.Function):
    """Identity on the forward pass; multiplies the gradient by -lambda on the backward pass."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None


def grad_reverse(x, lam: float):
    return _GradReverse.apply(x, lam)


class DomainClassifier(nn.Module):
    """G_d: MLP predicting the hospital, following Ganin et al. (2016).

    The hidden layers use BatchNorm. Without it, the reversed gradient pushed G_f
    features into a region where ~97% of G_d's ReLUs were never active. G_d then
    output the hospital prior for every patch, its weights stopped changing, and no
    adversarial gradient reached G_f: DANN became ERM even at lambda=0.1.
    BatchNorm re-centres the pre-activations each batch, so the units cannot all die.
    """

    def __init__(self, in_dim: int, n_domains: int, hidden: int = 1024, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(hidden, n_domains),
        )

    def forward(self, feats, lam: float):
        return self.net(grad_reverse(feats, lam))


class TumourNet(nn.Module):
    """G_f + G_y (+ G_d when n_domains > 0)."""

    def __init__(self, n_domains: int = 0, imagenet_init: bool = False):
        super().__init__()
        self.featurizer = Featurizer(imagenet_init)
        self.classifier = nn.Linear(Featurizer.out_dim, 2)
        self.domain_classifier = (DomainClassifier(Featurizer.out_dim, n_domains)
                                  if n_domains > 0 else None)

    def forward(self, x):
        feats = self.featurizer(x)
        return self.classifier(feats), feats


def ganin_lambda(progress: float, lam_max: float = 1.0, gamma: float = 10.0) -> float:
    """lambda_p = lam_max * (2 / (1 + exp(-gamma * p)) - 1), with p in [0, 1] the training progress.

    Starts at 0 so the domain classifier can't destabilise early training,
    then rises smoothly to lam_max (Ganin et al. 2016, Sec. 5.2.2).
    """
    return lam_max * (2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)
