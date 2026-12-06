"""Train ERM (shared baseline) or DANN on Camelyon17-WILDS.

Examples
    python train.py --method erm  --seed 0
    python train.py --method dann --seed 0 --lambda-max 1.0
    python train.py --method dann --adapt              # DA extension: unlabelled test-hospital patches
    python train.py --method erm --label-frac 0.1      # label-efficiency run
    python train.py --method erm --init-featurizer simclr_encoder.pt   # fine-tune a SimCLR encoder
    python train.py --method erm --init-featurizer simclr_encoder.pt --freeze-featurizer   # linear probe
    python train.py --data synthetic --epochs 2        # smoke test, no download

Model selection follows WILDS: the checkpoint with the best OOD-validation
(hospital 1) accuracy is kept, and its test-hospital accuracy is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from itertools import cycle
from pathlib import Path

import torch
import torch.nn.functional as F

from common.data import domain_lookup, get_loaders, num_domains
from common.evaluation import evaluate_splits, recompute_bn_stats, set_seed
from common.models import TumourNet, ganin_lambda


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["erm", "dann"], default="erm")
    p.add_argument("--data", choices=["camelyon", "synthetic"], default="camelyon")
    p.add_argument("--root", default=os.environ.get("FAI_DATA", "data"),
                   help="WILDS data directory (default: $FAI_DATA, else ./data)")
    p.add_argument("--no-download", action="store_true")
    p.add_argument("--out", default="runs", help="parent directory for run folders")
    p.add_argument("--name", default=None, help="run folder name (auto if omitted)")
    p.add_argument("--seed", type=int, default=0)
    # optimisation
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--max-steps-per-epoch", type=int, default=None, help="cap steps for quick runs")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3, help="G_f / G_y learning rate (SGD)")
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    # data variants
    p.add_argument("--label-frac", type=float, default=1.0)
    p.add_argument("--subset-seed", type=int, default=0, help="fixes WHICH labels are kept")
    p.add_argument("--color-jitter", action="store_true")
    p.add_argument("--imagenet-init", action="store_true")
    p.add_argument("--init-featurizer", default=None,
                   help="encoder weights to start from (e.g. SimCLR): a Featurizer state_dict or a "
                        "plain torchvision ResNet-18 state_dict with fc removed")
    p.add_argument("--freeze-featurizer", action="store_true",
                   help="linear probe: keep G_f fixed (weights and BatchNorm) and train only G_y")
    p.add_argument("--synthetic-n", type=int, default=200)
    p.add_argument("--bn-batches", type=int, default=200,
                   help="training batches used to recompute BatchNorm stats before each eval (0 = off)")
    # DANN
    p.add_argument("--lambda-max", type=float, default=1.0)
    p.add_argument("--lambda-schedule", choices=["ganin", "constant"], default="ganin")
    p.add_argument("--gamma", type=float, default=10.0, help="steepness of Ganin's lambda schedule")
    p.add_argument("--disc-lr", type=float, default=1e-2, help="G_d learning rate")
    p.add_argument("--disc-wd", type=float, default=0.0, help="G_d weight decay (see note in main)")
    p.add_argument("--adapt", action="store_true",
                   help="DANN domain-adaptation extension: add unlabelled test-hospital patches as a 4th domain")
    return p.parse_args(argv)


def run_name(a):
    parts = [a.method]
    if a.method == "dann":
        parts.append(f"lam{a.lambda_max:g}")
        if a.lambda_schedule == "constant":
            parts.append("const")
        if a.adapt:
            parts.append("adapt")
    if a.label_frac < 1:
        parts.append(f"frac{a.label_frac:g}")
    if a.init_featurizer:
        parts.append("init-" + Path(a.init_featurizer).stem)
    if a.freeze_featurizer:
        parts.append("lin")
    if a.data != "camelyon":
        parts.append(a.data)
    return "_".join(parts) + f"_s{a.seed}"


def load_featurizer_weights(featurizer, path):
    """Load encoder weights saved in any of the formats we have met:
    Featurizer().state_dict() (keys 'net.*'), a bare torchvision ResNet-18 state_dict
    (keys 'conv1.*', 'layer1.*', ... as SimClr.ipynb saves model.encoder), or a whole
    SimCLRModel state_dict (keys 'encoder.*', projection head dropped)."""
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    if any(k.startswith("encoder.") for k in sd):
        sd = {k[len("encoder."):]: v for k, v in sd.items() if k.startswith("encoder.")}
    sd = {k: v for k, v in sd.items() if not k.startswith(("projector.", "fc."))}
    if not any(k.startswith("net.") for k in sd):
        sd = {"net." + k: v for k, v in sd.items()}
    featurizer.load_state_dict(sd)  # strict: a wrong file fails loudly here


def main(argv=None):
    a = parse_args(argv)
    if a.adapt and a.method != "dann":
        raise SystemExit("--adapt only applies to --method dann")
    if a.freeze_featurizer and a.method != "erm":
        raise SystemExit("--freeze-featurizer (linear probe) only applies to --method erm")
    if a.freeze_featurizer and not a.init_featurizer:
        raise SystemExit("--freeze-featurizer needs --init-featurizer (a frozen random encoder is meaningless)")
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not a.no_amp and device.type == "cuda"
    out = Path(a.out) / (a.name or run_name(a))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    train_loader, eval_loaders, target_loader = get_loaders(
        a.data, a.root, a.batch_size, a.num_workers, a.label_frac, a.subset_seed,
        adapt=a.adapt, color_jitter=a.color_jitter, download=not a.no_download,
        synthetic_n=a.synthetic_n)

    dann = a.method == "dann"
    model = TumourNet(n_domains=num_domains(a.adapt) if dann else 0,
                      imagenet_init=a.imagenet_init).to(device)
    if a.init_featurizer:
        load_featurizer_weights(model.featurizer, a.init_featurizer)
        print(f"loaded featurizer weights from {a.init_featurizer}")

    if a.freeze_featurizer:
        for p_ in model.featurizer.parameters():
            p_.requires_grad = False
        # SimCLR's BatchNorm statistics come from colour-jittered views; re-estimate them
        # once on plain training patches. They then stay fixed while the head trains.
        if a.bn_batches > 0:
            recompute_bn_stats(model, train_loader, device, a.bn_batches, amp)
        groups = [{"params": model.classifier.parameters(), "lr": a.lr}]
    else:
        groups = [{"params": list(model.featurizer.parameters()) + list(model.classifier.parameters()),
                   "lr": a.lr}]
    if dann:
        # G_d gets its own weight decay. With the shared 1e-2, G_d's weights decayed to
        # exactly zero within one epoch: it then output the hospital prior for every
        # patch, sent no adversarial gradient to G_f, and DANN silently became ERM.
        groups.append({"params": model.domain_classifier.parameters(), "lr": a.disc_lr,
                       "weight_decay": a.disc_wd})
    opt = torch.optim.SGD(groups, momentum=a.momentum, weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    lut = domain_lookup(a.adapt).to(device)
    steps_per_epoch = len(train_loader)
    if a.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, a.max_steps_per_epoch)
    total_steps = a.epochs * steps_per_epoch
    target_iter = cycle(target_loader) if target_loader is not None else None

    # Chance level for the domain classifier (majority hospital share in the
    # training set). If G_d's accuracy approaches this, features carry little
    # hospital information.
    hosp = train_loader.dataset.hospitals
    counts = torch.bincount(hosp, minlength=5).float()
    domain_chance = float(counts.max() / counts.sum())

    history, best = [], {"val": -1.0}
    step = 0
    for epoch in range(a.epochs):
        model.train()
        if a.freeze_featurizer:
            model.featurizer.eval()  # frozen BatchNorm statistics too
        t0 = time.time()
        agg = {"loss_y": 0.0, "loss_d": 0.0, "acc_y": 0.0, "acc_d": 0.0, "n": 0}
        for i, (x, y, h) in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            x, y, h = x.to(device, non_blocking=True), y.to(device), h.to(device)
            progress = step / max(1, total_steps)
            lam = (ganin_lambda(progress, a.lambda_max, a.gamma) if a.lambda_schedule == "ganin"
                   else a.lambda_max)

            with torch.autocast(device_type=device.type, enabled=amp):
                d_labels = lut[h]
                if target_iter is not None:
                    # Unlabelled target patches go through G_f and G_d only.
                    xt, _, ht = next(target_iter)
                    xt, ht = xt.to(device, non_blocking=True), ht.to(device)
                    feats_all = model.featurizer(torch.cat([x, xt]))
                    feats = feats_all[: len(x)]
                    d_labels = torch.cat([d_labels, lut[ht]])
                else:
                    feats_all = feats = model.featurizer(x)
                logits = model.classifier(feats)
                loss_y = F.cross_entropy(logits, y)
                loss = loss_y
                if dann:
                    # G_d minimises L_d; the gradient reversal layer makes G_f
                    # receive -lam * dL_d, i.e. G_f maximises L_d.
                    d_logits = model.domain_classifier(feats_all, lam)
                    loss_d = F.cross_entropy(d_logits, d_labels)
                    loss = loss + loss_d

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            n = len(y)
            agg["n"] += n
            agg["loss_y"] += loss_y.item() * n
            agg["acc_y"] += (logits.argmax(1) == y).float().sum().item()
            if dann:
                agg["loss_d"] += loss_d.item() * n
                agg["acc_d"] += (d_logits.argmax(1) == d_labels).float().mean().item() * n
            step += 1
            if step % 200 == 0:
                msg = f"ep {epoch} step {step}/{total_steps} loss_y {agg['loss_y']/agg['n']:.4f}"
                if dann:
                    msg += f" loss_d {agg['loss_d']/agg['n']:.4f} acc_d {agg['acc_d']/agg['n']:.3f} lam {lam:.3f}"
                print(msg, flush=True)

        if a.bn_batches > 0 and not a.freeze_featurizer:
            recompute_bn_stats(model, train_loader, device, a.bn_batches, amp)
        accs = evaluate_splits(model, eval_loaders, device, amp)
        rec = {"epoch": epoch, "step": step, "time_s": round(time.time() - t0, 1),
               "train_loss_y": agg["loss_y"] / agg["n"], "train_acc": agg["acc_y"] / agg["n"],
               **{f"{k}_acc": v for k, v in accs.items()}}
        if dann:
            rec.update(train_loss_d=agg["loss_d"] / agg["n"], train_domain_acc=agg["acc_d"] / agg["n"],
                       domain_chance=domain_chance, lambda_end=lam,
                       # ~0 means G_d has collapsed (see the disc_wd note above)
                       disc_weight_norm=sum(p.norm().item() for n, p in
                                            model.domain_classifier.named_parameters()
                                            if n.endswith("weight")))
        history.append(rec)
        print(json.dumps(rec), flush=True)

        ckpt = {"model": model.state_dict(), "config": vars(a), "epoch": epoch}
        torch.save(ckpt, out / "last.pt")
        if accs["val"] > best["val"]:
            best = {**accs, "epoch": epoch}
            torch.save(ckpt, out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))

    metrics = {"run": out.name, "method": a.method, "seed": a.seed, "label_frac": a.label_frac,
               "lambda_max": a.lambda_max if dann else None, "adapt": a.adapt,
               "init_featurizer": a.init_featurizer, "freeze_featurizer": a.freeze_featurizer,
               "selected_by_ood_val": best, "last_epoch": history[-1]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done. best (by OOD val) epoch {best['epoch']}: "
          f"id_val {best['id_val']:.4f}  val {best['val']:.4f}  test {best['test']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
