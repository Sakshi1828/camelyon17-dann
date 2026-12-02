"""Evaluate a trained checkpoint and export what the analysis scripts need.

    python evaluate.py runs/dann_lam1_s0            # uses best.pt
    python evaluate.py runs/dann_lam1_s0 --ckpt last.pt

Writes into the run folder:
    eval.json          accuracy per split (+ per hospital)
    features.npz       512-d features from up to --n-feats patches per split (for t-SNE / probe)
    errors_test.png    the most confidently wrong test-hospital patches (failure analysis)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common.data import get_loaders, num_domains
from common.evaluation import accuracy, predict
from common.models import TumourNet


def save_error_grid(loader, res, path, k=32):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wrong = np.flatnonzero(res["pred"] != res["y"])
    if len(wrong) == 0:
        print("no test errors to plot")
        return
    conf = np.abs(res["prob"][wrong] - 0.5)  # most confident mistakes first
    pick = wrong[np.argsort(-conf)][:k]
    cols = 8
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.8))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), pick):
        x, y, _ = loader.dataset[int(i)]
        ax.imshow(x.permute(1, 2, 0).numpy())
        ax.set_title(f"y={y} p={res['prob'][i]:.2f}", fontsize=7)
    fig.suptitle("Most confident errors on the test hospital (p = P(tumour))", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--ckpt", default="best.pt")
    p.add_argument("--root", default=None, help="override data root from the run config")
    p.add_argument("--n-feats", type=int, default=3000, help="patches per split kept for t-SNE")
    p.add_argument("--num-workers", type=int, default=4)
    a = p.parse_args(argv)

    run = Path(a.run_dir)
    ckpt = torch.load(run / a.ckpt, map_location="cpu")
    cfg = ckpt["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = TumourNet(n_domains=num_domains(cfg["adapt"]) if cfg["method"] == "dann" else 0)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    # Accuracy uses the whole split; features are a fixed-seed random subsample
    # (eval loaders are ordered by slide, so a prefix would cover only a few slides).
    _, loaders, _ = get_loaders(cfg["data"], a.root or cfg["root"], cfg["batch_size"], a.num_workers,
                                download=False, synthetic_n=cfg.get("synthetic_n", 200))
    report, feats = {"checkpoint": a.ckpt, "epoch": ckpt["epoch"]}, {}
    for split, loader in loaders.items():
        res = predict(model, loader, device, keep_features=True)
        report[split] = {"acc": accuracy(res), "n": int(len(res["y"]))}
        for h in np.unique(res["hospital"]):
            m = res["hospital"] == h
            report[split][f"acc_hospital{int(h)}"] = float((res["pred"][m] == res["y"][m]).mean())
        rng = np.random.default_rng(0)
        keep = rng.choice(len(res["y"]), size=min(a.n_feats, len(res["y"])), replace=False)
        for k in ("feats", "y", "pred", "hospital"):
            feats[f"{split}_{k}"] = res[k][keep]
        if split == "test":
            save_error_grid(loader, res, run / "errors_test.png")
        print(f"{split}: acc {report[split]['acc']:.4f} (n={report[split]['n']})")

    (run / "eval.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(run / "features.npz", **feats)
    print(f"wrote eval.json, features.npz, errors_test.png to {run}")


if __name__ == "__main__":
    main()
