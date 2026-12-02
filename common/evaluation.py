"""Shared evaluation code: accuracy per split, feature extraction, seeding."""
from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def recompute_bn_stats(model, loader, device, n_batches=200, amp=True):
    """'Precise BN': re-estimate BatchNorm running statistics from n_batches of
    training data before evaluating. No weights change.

    The default running statistics are an exponential average dominated by the
    last ~10 training batches. On Camelyon17, stain differences between batches
    make that estimate noisy: one ERM checkpoint scored 62.6% in-distribution with
    the default statistics and 97.6% after recomputing them.
    """
    bns = [m for m in model.featurizer.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [bn.momentum for bn in bns]
    for bn in bns:
        bn.reset_running_stats()
        bn.momentum = None  # cumulative average over all batches seen
    was_training = model.training
    model.train()
    for i, (x, _, _) in enumerate(loader):
        if i >= n_batches:
            break
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            model.featurizer(x.to(device, non_blocking=True))
    for bn, mom in zip(bns, momenta):
        bn.momentum = mom
    model.train(was_training)


@torch.no_grad()
def predict(model, loader, device, amp=True, keep_features=False, max_items=None):
    """Runs the model over a loader. Returns a dict of numpy arrays:
    y, pred, prob (P(tumour)), hospital, and optionally feats."""
    model.eval()
    out = {"y": [], "pred": [], "prob": [], "hospital": [], "feats": []}
    seen = 0
    for x, y, h in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits, feats = model(x)
        prob = logits.float().softmax(1)[:, 1]
        out["y"].append(y.numpy())
        out["pred"].append(logits.argmax(1).cpu().numpy())
        out["prob"].append(prob.cpu().numpy())
        out["hospital"].append(h.numpy())
        if keep_features:
            out["feats"].append(feats.float().cpu().numpy())
        seen += len(y)
        if max_items is not None and seen >= max_items:
            break
    res = {k: np.concatenate(v) for k, v in out.items() if v}
    if max_items is not None:
        res = {k: v[:max_items] for k, v in res.items()}
    return res


def accuracy(res) -> float:
    return float((res["pred"] == res["y"]).mean())


def evaluate_splits(model, loaders: dict, device, amp=True) -> dict:
    """{'id_val': acc, 'val': acc, 'test': acc}"""
    return {split: accuracy(predict(model, loader, device, amp)) for split, loader in loaders.items()}
