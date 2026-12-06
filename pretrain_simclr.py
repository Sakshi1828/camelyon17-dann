"""SimCLR pretraining, ported from SimClr.ipynb (Arunachalam's notebook) into a script.

Same configuration as the notebook: ResNet-18 from scratch, projection head 512->512->128,
NT-Xent with temperature 0.5, Adam lr 1e-3, batch 256, AMP, a fixed random subset of
30,000 training patches (hospitals 0, 3, 4; labels unused), 30 epochs, colour-jitter strength 0.5.

Saves the encoder state_dict (bare torchvision resnet18 with fc=Identity), which
train.py --init-featurizer loads.

    python pretrain_simclr.py --root C:/Users/ASUS/fai_data
    python pretrain_simclr.py --root ... --epochs 1 --max-steps 5   # quick check

A per-epoch checkpoint (<out>.ckpt) lets a stopped run continue with --resume.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset


def simclr_augmentation(img_size=96, strength=1.0):
    cj = T.ColorJitter(brightness=0.8 * strength, contrast=0.8 * strength,
                       saturation=0.8 * strength, hue=min(0.2 * strength, 0.5))
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([cj], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.ToTensor(),
    ])


class TwoViewDataset(torch.utils.data.Dataset):
    """(view1, view2): two independent augmentations of the same patch; no label."""
    def __init__(self, base, transform):
        self.base, self.transform = base, transform

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, _, _ = self.base[i]
        return self.transform(x), self.transform(x)


class SimCLRModel(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        backbone = models.resnet18(weights=None)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.projector = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU(),
                                       nn.Linear(feat_dim, proj_dim))

    def forward(self, x):
        f = self.encoder(x)
        return f, self.projector(f)


def nt_xent_loss(z1, z2, temperature=0.5):
    n = z1.shape[0]
    z = torch.cat([F.normalize(z1, dim=1), F.normalize(z2, dim=1)], dim=0)
    sim = (z @ z.T) / temperature
    sim = sim.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    labels = torch.arange(n, device=z.device)
    labels = torch.cat([labels + n, labels], dim=0)
    return F.cross_entropy(sim, labels)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("FAI_DATA", "data"))
    p.add_argument("--out", default="simclr_s0.5_e30.pth")
    p.add_argument("--subset-size", type=int, default=30000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--strength", type=float, default=0.5)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=None, help="cap steps per epoch (quick check)")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    from wilds import get_dataset
    ds = get_dataset(dataset="camelyon17", root_dir=a.root, download=False)
    raw = ds.get_subset("train", transform=None)
    idx = np.random.default_rng(a.seed).choice(len(raw), size=min(a.subset_size, len(raw)), replace=False)
    loader = DataLoader(TwoViewDataset(Subset(raw, idx.tolist()), simclr_augmentation(96, a.strength)),
                        batch_size=a.batch_size, shuffle=True, num_workers=a.num_workers,
                        drop_last=True, pin_memory=True, persistent_workers=a.num_workers > 0)

    model = SimCLRModel(a.proj_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    ckpt_path, log_path = a.out + ".ckpt", a.out + ".log.json"
    start, log = 0, []
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        start, log = ck["epoch"], ck["log"]
        print(f"resumed at epoch {start}", flush=True)

    model.train()
    for epoch in range(start, a.epochs):
        running, steps, t0 = 0.0, 0, time.time()
        for v1, v2 in loader:
            v1, v2 = v1.to(device, non_blocking=True), v2.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                _, z1 = model(v1)
                _, z2 = model(v2)
            loss = nt_xent_loss(z1.float(), z2.float(), a.temperature)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            running += loss.item(); steps += 1
            if a.max_steps and steps >= a.max_steps:
                break
        log.append({"epoch": epoch + 1, "loss": running / steps, "time_s": round(time.time() - t0, 1)})
        print(f"epoch {epoch + 1}/{a.epochs}  loss={running / steps:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch + 1, "log": log}, ckpt_path)

    torch.save(model.encoder.state_dict(), a.out)
    with open(log_path, "w") as f:
        json.dump({"config": vars(a), "log": log}, f, indent=2)
    print("saved encoder to", a.out, flush=True)


if __name__ == "__main__":
    main()
