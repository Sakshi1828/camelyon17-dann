"""DANN analysis: is hospital information actually removed from the features?

    python analysis/features.py runs/erm_s0 runs/dann_lam1_s0

For each run (after evaluate.py has written features.npz) this produces:
  * tsne.png   - t-SNE of features, coloured by hospital (left) and by tumour label (right)
  * probe.json - a hospital-prediction probe: logistic regression trained on frozen
                 features to predict which hospital a patch came from (5-fold CV
                 accuracy vs. majority-class chance), over the 3 source hospitals
                 ("source3", the headline number) and over all 5 ("all5").
                 Lower = more invariant.

t-SNE pictures are suggestive; the probe gives a number you can put in a table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE_HOSPITALS = (0, 3, 4)
HOSPITAL_NAMES ={0: "H0 (train)", 1: "H1 (OOD val)", 2: "H2 (test)", 3: "H3 (train)", 4: "H4 (train)"}


def load(run: Path):
    z = np.load(run / "features.npz")
    splits = [s for s in ("id_val", "val", "test") if f"{s}_feats" in z.files]
    get = lambda s, k: z[f"{s}_{k}"]
    X = np.concatenate([get(s, "feats") for s in splits])
    h = np.concatenate([get(s, "hospital") for s in splits])
    y = np.concatenate([get(s, "y") for s in splits])
    return X, h, y


def probe(X, h, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    n_splits = min(5, np.bincount(h)[np.bincount(h) > 0].min())
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = cross_val_score(clf, X, h, cv=cv)
    chance = np.bincount(h).max() / len(h)
    return {"hospital_probe_acc": float(scores.mean()), "std": float(scores.std()),
            "chance": float(chance), "n": int(len(h))}


def tsne_plot(X, h, y, title, path, max_points=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(max_points, len(X)), replace=False)
    X, h, y = X[idx], h[idx], y[idx]
    emb = TSNE(n_components=2, init="pca", perplexity=30, random_state=seed).fit_transform(
        StandardScaler().fit_transform(X))
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for hh in np.unique(h):
        m = h == hh
        axes[0].scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.6, label=HOSPITAL_NAMES.get(int(hh), hh))
    axes[0].set_title("coloured by hospital")
    axes[0].legend(markerscale=4, fontsize=8)
    for yy, name in [(0, "normal"), (1, "tumour")]:
        m = y == yy
        axes[1].scatter(emb[m, 0], emb[m, 1], s=3, alpha=0.6, label=name)
    axes[1].set_title("coloured by label")
    axes[1].legend(markerscale=4, fontsize=8)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--no-tsne", action="store_true")
    a = p.parse_args(argv)
    for r in map(Path, a.runs):
        X, h, y = load(r)
        # all5: every hospital; source3: only the 3 training hospitals, i.e. exactly
        # what DANN's domain classifier was trained to be fooled on.
        src = np.isin(h, SOURCE_HOSPITALS)
        res = {"all5": probe(X, h), "source3": probe(X[src], h[src])}
        res["hospital_probe_acc"] = res["source3"]["hospital_probe_acc"]
        (r / "probe.json").write_text(json.dumps(res, indent=2))
        for k in ("source3", "all5"):
            print(f"{r.name} [{k}]: hospital probe acc {res[k]['hospital_probe_acc']:.3f} "
                  f"+/- {res[k]['std']:.3f} (chance {res[k]['chance']:.3f})")
        if not a.no_tsne:
            tsne_plot(X, h, y, r.name, r / "tsne.png")
            print(f"  wrote {r / 'tsne.png'}")


if __name__ == "__main__":
    main()
