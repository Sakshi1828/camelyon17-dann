"""Shared data pipeline for Camelyon17-WILDS (used by ERM, DANN and SimCLR fine-tuning).

Every dataset item is a triple (x, y, h):
    x : float tensor [3, 96, 96] in [0, 1]
    y : tumour label (0/1), or -1 for unlabelled patches
    h : raw hospital id in {0, ..., 4}

Official WILDS split for Camelyon17:
    train / id_val : hospitals 0, 3, 4   (source)
    val            : hospital 1          (OOD validation, used for model selection)
    test           : hospital 2          (held-out test hospital)

Hospital ids are kept raw here; training code maps them to domain-classifier
indices (see TRAIN_HOSPITALS / domain_lookup).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T

TRAIN_HOSPITALS = (0, 3, 4)
VAL_HOSPITAL = 1
TEST_HOSPITAL = 2
EVAL_SPLITS = ("id_val", "val", "test")


def domain_lookup(adapt: bool) -> torch.Tensor:
    """Map raw hospital id -> domain-classifier class index.

    Domain generalization: the 3 source hospitals become classes 0..2.
    Domain adaptation (extension): the test hospital becomes class 3.
    Hospitals not used by the discriminator map to -1.
    """
    lut = torch.full((5,), -1, dtype=torch.long)
    for i, h in enumerate(TRAIN_HOSPITALS):
        lut[h] = i
    if adapt:
        lut[TEST_HOSPITAL] = len(TRAIN_HOSPITALS)
    return lut


def num_domains(adapt: bool) -> int:
    return len(TRAIN_HOSPITALS) + int(adapt)


def build_transforms(train: bool, color_jitter: bool = False):
    ops = []
    if train:
        # Flips are label-preserving for histology patches.
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip()]
        if color_jitter:
            ops.append(T.ColorJitter(0.2, 0.2, 0.2, 0.05))
    ops.append(T.ToTensor())
    return T.Compose(ops)


class WildsTriples(Dataset):
    """Wraps a WILDS subset so that items are (x, y, hospital)."""

    def __init__(self, subset, hospital_col: int, labelled: bool = True):
        self.subset = subset
        self.hospital_col = hospital_col
        self.labelled = labelled
        # Cached so we can stratify / count without loading images.
        meta = subset.metadata_array
        self.hospitals = meta[:, hospital_col].long()
        self.labels = subset.y_array.long() if labelled else None

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, i):
        if self.labelled:
            x, y, meta = self.subset[i]
            return x, int(y), int(meta[self.hospital_col])
        x, meta = self.subset[i]
        return x, -1, int(meta[self.hospital_col])


class SyntheticPatches(Dataset):
    """Tiny fake dataset for smoke tests: no download, runs on CPU in seconds.

    Tumour patches get a bright central blob (the 'real' signal); each hospital
    adds its own colour cast (the spurious, site-specific cue DANN should remove).
    """

    CASTS = torch.tensor([[0.15, 0.0, 0.1], [0.0, 0.15, 0.0], [0.1, 0.1, 0.0],
                          [0.0, 0.0, 0.2], [0.2, 0.05, 0.05]])

    def __init__(self, hospitals, n_per_hospital=200, labelled=True, seed=0, size=96):
        g = torch.Generator().manual_seed(seed)
        self.items = []
        yy, xx = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
        blob = (((yy - size / 2) ** 2 + (xx - size / 2) ** 2) < (size / 6) ** 2).float()
        for h in hospitals:
            for _ in range(n_per_hospital):
                y = int(torch.randint(0, 2, (1,), generator=g))
                x = 0.4 + 0.15 * torch.rand(3, size, size, generator=g)
                x = x + self.CASTS[h].view(3, 1, 1)
                if y == 1:
                    x = x + 0.25 * blob
                self.items.append((x.clamp(0, 1), y if labelled else -1, h))
        self.hospitals = torch.tensor([it[2] for it in self.items])
        self.labels = torch.tensor([it[1] for it in self.items]) if labelled else None
        self.labelled = labelled

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def label_subset(ds, frac: float, seed: int):
    """Stratified (by hospital x label) random subset for label-efficiency runs.

    The subset depends only on `seed`, so ERM, DANN and SimCLR fine-tuning can
    be compared on exactly the same labelled patches.
    """
    if frac >= 1.0:
        return ds
    rng = np.random.default_rng(seed)
    strata = ds.hospitals.numpy() * 2 + ds.labels.numpy()
    keep = []
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        k = max(1, int(round(frac * len(idx))))
        keep.append(rng.choice(idx, size=k, replace=False))
    keep = np.sort(np.concatenate(keep))
    sub = Subset(ds, keep.tolist())
    sub.hospitals = ds.hospitals[keep]
    sub.labels = ds.labels[keep]
    return sub


def _load_camelyon(root, color_jitter, adapt, download):
    from wilds import get_dataset  # imported lazily so synthetic runs need no wilds

    full = get_dataset(dataset="camelyon17", root_dir=root, download=download)
    hcol = full.metadata_fields.index("hospital")
    train = WildsTriples(full.get_subset("train", transform=build_transforms(True, color_jitter)), hcol)
    evals = {s: WildsTriples(full.get_subset(s, transform=build_transforms(False)), hcol)
             for s in EVAL_SPLITS}
    target = None
    if adapt:
        unl = get_dataset(dataset="camelyon17", root_dir=root, download=download, unlabeled=True)
        target = WildsTriples(
            unl.get_subset("test_unlabeled", transform=build_transforms(True, color_jitter)),
            unl.metadata_fields.index("hospital"), labelled=False)
    return train, evals, target


def _load_synthetic(adapt, n):
    train = SyntheticPatches(TRAIN_HOSPITALS, n, seed=0)
    evals = {
        "id_val": SyntheticPatches(TRAIN_HOSPITALS, n // 4, seed=1),
        "val": SyntheticPatches([VAL_HOSPITAL], n // 2, seed=2),
        "test": SyntheticPatches([TEST_HOSPITAL], n // 2, seed=3),
    }
    target = SyntheticPatches([TEST_HOSPITAL], n, labelled=False, seed=4) if adapt else None
    return train, evals, target


def get_loaders(data="camelyon", root="data", batch_size=32, num_workers=4, label_frac=1.0,
                subset_seed=0, adapt=False, color_jitter=False, download=True, synthetic_n=200):
    """Returns (train_loader, eval_loaders: dict, target_loader or None)."""
    if data == "camelyon":
        train, evals, target = _load_camelyon(root, color_jitter, adapt, download)
    elif data == "synthetic":
        train, evals, target = _load_synthetic(adapt, synthetic_n)
    else:
        raise ValueError(data)

    train = label_subset(train, label_frac, subset_seed)
    # Only the training loader keeps its workers alive between epochs. On Windows
    # each worker is a full Python process; making the eval loaders persistent too
    # meant ~16 idle processes and an out-of-memory crash (error 1455) on 16 GB.
    pin = torch.cuda.is_available()
    train_kw = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    eval_kw = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=False)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, **train_kw)
    eval_loaders = {s: DataLoader(d, batch_size=batch_size * 4, shuffle=False, **eval_kw)
                    for s, d in evals.items()}
    target_loader = (DataLoader(target, batch_size=batch_size, shuffle=True, drop_last=True, **train_kw)
                     if target is not None else None)
    return train_loader, eval_loaders, target_loader
