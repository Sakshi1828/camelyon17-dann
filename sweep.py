"""Launch the experiment grids from the proposal (sequentially, one GPU).

    python sweep.py main      # ERM vs DANN, 3 seeds           (main comparison)
    python sweep.py lambda    # DANN lambda_max in {0.1, 0.3, 1, 3}, 3 seeds  (lambda sensitivity)
    python sweep.py labels    # ERM and DANN at 1%, 10% labels, 3 seeds       (label efficiency)
    python sweep.py adapt     # DANN + unlabelled test-hospital patches, 3 seeds (DA extension)
    python sweep.py simclr    # SimCLR encoder: linear probe + fine-tune at 100/10/1% labels, 3 seeds
                              # (expects simclr_s0.5_e30.pth here; another file: -- --init-featurizer X.pth)
    python sweep.py main --dry-run      # print the commands only

Extra arguments after `--` are passed to every train.py call, e.g.
    python sweep.py main -- --epochs 3 --num-workers 6
Runs whose metrics.json already exists are skipped, so a sweep can be resumed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = (0, 1, 2)
SIMCLR_CKPT = "simclr_s0.5_e30.pth"
GRIDS = {
    "main": [["--method", "erm"], ["--method", "dann", "--lambda-max", "1"]],
    "lambda": [["--method", "dann", "--lambda-max", str(l)] for l in (0.1, 0.3, 1, 3)],
    "labels": [[*m, "--label-frac", f] for f in ("0.01", "0.1")
               for m in (["--method", "erm"], ["--method", "dann", "--lambda-max", "1"])],
    "adapt": [["--method", "dann", "--lambda-max", "1", "--adapt"]],
    # Partner's SimCLR encoder (SimClr.ipynb), run through the same pipeline as ERM/DANN:
    # same label subsets, OOD-val model selection, precise BN and evaluation.
    "simclr": [["--method", "erm", "--init-featurizer", SIMCLR_CKPT, *mode, *frac]
               for frac in ([], ["--label-frac", "0.1"], ["--label-frac", "0.01"])
               for mode in (["--freeze-featurizer"], [])],
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("grid", choices=GRIDS)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--out", default="runs")
    p.add_argument("--dry-run", action="store_true")
    a, extra = p.parse_known_args()
    extra = [e for e in extra if e != "--"]

    sys.path.insert(0, str(Path(__file__).parent))
    from train import parse_args, run_name

    for cfg in GRIDS[a.grid]:
        for seed in a.seeds:
            args = [*cfg, "--seed", str(seed), "--out", a.out, *extra]
            run_dir = Path(a.out) / run_name(parse_args(args))
            if (run_dir / "metrics.json").exists():
                print(f"skip (done): {run_dir}")
                continue
            cmd = [sys.executable, "train.py", *args]
            print(" ".join(cmd), flush=True)
            if not a.dry_run:
                subprocess.run(cmd, check=True, cwd=Path(__file__).parent)


if __name__ == "__main__":
    main()
