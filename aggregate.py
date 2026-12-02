"""Collect runs/*/metrics.json into a mean ± std table over seeds.

    python aggregate.py               # prints a Markdown table, writes runs/results.csv

Columns: in-distribution val (hospitals 0/3/4), OOD val (hospital 1),
test (hospital 2), and the generalization gap id_val - test. If
analysis/features.py has been run, the hospital-probe accuracy is included too.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    # hospital probe column = source-hospital probe (see analysis/features.py)
    a = p.parse_args()

    groups = defaultdict(list)
    for mf in sorted(Path(a.runs).glob("*/metrics.json")):
        m = json.loads(mf.read_text())
        config = re.sub(r"_s\d+$", "", m["run"])
        b = m["selected_by_ood_val"]
        row = {"id_val": b["id_val"], "val": b["val"], "test": b["test"], "gap": b["id_val"] - b["test"]}
        probe = mf.parent / "probe.json"
        if probe.exists():
            row["probe"] = json.loads(probe.read_text())["hospital_probe_acc"]
        groups[config].append(row)

    if not groups:
        raise SystemExit(f"no metrics.json found under {a.runs}/")

    cols = ["id_val", "val", "test", "gap", "probe"]
    lines = ["| config | seeds | ID val | OOD val (H1) | test (H2) | gap (ID - test) | hospital probe |",
             "|---|---|---|---|---|---|---|"]
    out_rows = []
    for config, rows in sorted(groups.items()):
        cells, rec = [], {"config": config, "n_seeds": len(rows)}
        for c in cols:
            vals = np.array([r[c] for r in rows if c in r])
            if len(vals) == 0:
                cells.append("-")
                continue
            mu, sd = vals.mean() * 100, vals.std(ddof=1) * 100 if len(vals) > 1 else 0.0
            cells.append(f"{mu:.1f} ± {sd:.1f}")
            rec[f"{c}_mean"], rec[f"{c}_std"] = round(mu, 2), round(sd, 2)
        lines.append(f"| {config} | {len(rows)} | " + " | ".join(cells) + " |")
        out_rows.append(rec)

    table = "\n".join(lines)
    print(table.replace("±", "+/-"))  # Windows consoles often can't print ±
    (Path(a.runs) / "results.md").write_text(table + "\n", encoding="utf-8")
    keys = sorted({k for r in out_rows for k in r}, key=lambda k: (k != "config", k != "n_seeds", k))
    with open(Path(a.runs) / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nwrote {Path(a.runs) / 'results.md'} and results.csv")


if __name__ == "__main__":
    main()
