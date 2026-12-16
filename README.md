# Does a tumour detector still work at a new hospital? Domain-adversarial training on Camelyon17

A tumour classifier for lymph-node histology patches can score ~97% on held-out patches from the hospitals
it was trained on and still drop to ~66% at a hospital it has never seen. This project tests whether
**domain-adversarial training (DANN, Ganin et al. 2016)** closes that gap by removing hospital-specific
information from the learned features. On Camelyon17-WILDS, across 3 seeds and a λ sweep, **it did not.**

`PyTorch` · `ResNet-18` · `domain adaptation` · `WILDS` · `scikit-learn` · `t-SNE`

> Team project for CS 5100 (Foundations of AI), Northeastern University. **My part:** the shared data
> pipeline, the ERM baseline, the shared evaluation code, and DANN with all of its analyses. A teammate's
> SimCLR pre-training plugs into the same `train.py` through `--init-featurizer`.

## Results

Trained on hospitals 0, 3 and 4. The model was selected on hospital 1 and tested on hospital 2. Accuracy (%), mean ± std over 3 seeds.

| Method | In-distribution val | Unseen test hospital | Gap | Hospital probe ↓ |
|---|---|---|---|---|
| ERM baseline | 96.9 ± 0.4 | **66.6 ± 5.0** | 30.3 ± 5.4 | 81.1 ± 12.5 |
| DANN, λ = 0.1 | 96.8 ± 1.1 | 60.7 ± 6.3 | 36.1 ± 7.2 | 78.3 ± 11.3 |
| DANN, λ = 0.3 | 97.5 ± 0.4 | 66.4 ± 6.9 | 31.1 ± 6.6 | 70.7 ± 6.2 |
| DANN, λ = 1 | 97.6 ± 0.3 | 66.5 ± 6.9 | 31.2 ± 6.6 | 75.5 ± 5.6 |
| DANN, λ = 3 | 96.7 ± 1.6 | 62.7 ± 12.8 | 34.0 ± 12.0 | 81.8 ± 8.3 |
| ERM, 10% labels | 94.9 ± 1.3 | 70.2 ± 8.2 | 24.7 ± 8.0 | 88.2 ± 1.2 |
| DANN λ = 1, 10% labels | 93.2 ± 1.2 | 69.5 ± 5.8 | 23.7 ± 4.7 | 84.7 ± 4.4 |
| ERM, 1% labels | 89.9 ± 1.1 | 60.4 ± 10.3 | 29.5 ± 9.7 | 83.0 ± 1.3 |
| DANN λ = 1, 1% labels | 72.5 ± 5.2 | 59.8 ± 8.7 | 12.7 ± 12.8 | 84.7 ± 1.2 |

*Hospital probe:* a logistic regression trained on frozen features to predict which of the 3 training
hospitals a patch came from (chance = 44.1%). Lower means less hospital information is left in the features.
Full table: [`runs/results.md`](runs/results.md).

**What I found**

* **DANN did not beat the baseline on the unseen hospital.** Every DANN setting is within one standard
  deviation of ERM. The ~30-point gap between seen and unseen hospitals remained.
* **Hospital information was reduced, not removed.** At λ = 0.3–1 the probe drops from 81% to 71–76%,
  but it stays far above chance (44%). Fooling the discriminator during training is not the same as having
  hospital-invariant features. The probe is what shows the difference.
* **The test hospital still forms its own cluster.** In the t-SNE of DANN features below, hospital 2 (green)
  sits apart from the training hospitals even though tumour and normal separate cleanly.
* **Seed variance is large** (up to ±12.8 points on the test hospital), so single-seed comparisons on
  Camelyon17 are unreliable.

![t-SNE of DANN (λ = 1) features, coloured by hospital and by label](assets/tsne_dann_lam1.png)

### Comparison with SimCLR pre-training (teammate's method, same pipeline)

SimCLR encoder pre-trained without labels on 30k patches from the training hospitals (30 epochs,
batch 256, τ = 0.5, colour-jitter strength 0.5; `pretrain_simclr.py`), then trained on labels through the
same `train.py`, label subsets, hospital-1 model selection and evaluation as ERM and DANN. 3 seeds each.

| Method | Labels | In-distribution val | Unseen test hospital | Gap | Hospital probe |
|---|---|---|---|---|---|
| SimCLR + linear probe | 100% | 93.4 ± 0.3 | **86.8 ± 0.8** | 6.6 ± 0.9 | 90.2 ± 0.1 |
| SimCLR + fine-tune | 100% | 97.3 ± 0.3 | 73.8 ± 2.8 | 23.5 ± 2.8 | 86.7 ± 8.0 |
| SimCLR + linear probe | 10% | 92.5 ± 0.5 | 85.1 ± 1.6 | 7.4 ± 1.2 | 90.1 ± 0.0 |
| SimCLR + fine-tune | 10% | 95.4 ± 0.6 | 78.2 ± 1.3 | 17.2 ± 1.7 | 88.8 ± 1.0 |
| SimCLR + linear probe | 1% | 92.0 ± 0.3 | 83.8 ± 0.8 | 8.2 ± 1.1 | 90.0 ± 0.1 |
| SimCLR + fine-tune | 1% | 93.1 ± 0.1 | 81.6 ± 0.5 | 11.5 ± 0.6 | 89.7 ± 1.1 |

* **SimCLR transfers far better:** a frozen SimCLR encoder reaches 86.8% on the unseen hospital, about 20
  points above ERM and DANN, with a much smaller seed spread. Even with 1% of the labels it beats ERM with all of them.
* **Fine-tuning gives some of that back.** Updating the encoder on source labels raises in-distribution
  accuracy but lowers test-hospital accuracy (73.8% vs 86.8%).
* **Robust features do not need to be hospital-invariant.** SimCLR features identify the hospital *more*
  reliably (probe ≈ 90%) than ERM's (81%), yet transfer best. Removing hospital information, DANN's goal,
  was not what made the difference here.
* For reference, the WILDS leaderboard reports ERM 70.3 ± 6.4, DANN 68.4 ± 9.2 and SwAV 91.4 ± 2.0 on this
  test hospital (DenseNet-121; DANN and SwAV also use unlabelled target-hospital data).

## Three silent bugs I found in DANN training

Each one made DANN quietly train as plain ERM, or made results depend on noise. They are fixed in the
code, every reported number uses the fixed version, and the details are in *Things to watch for* below.

1. **Noisy BatchNorm statistics.** The same checkpoint scored 62.6% or 97.6% in-distribution
   depending only on its BN running stats. I fixed it by recomputing BN statistics over 200 batches before every evaluation.
2. **Weight decay zeroed the discriminator.** At the discriminator's 10× learning rate, the shared weight decay drove its
   weights to zero within one epoch. After that it only output the hospital prior.
3. **Dead discriminator ReLUs.** The reversed gradient pushed features to where 97% of the
   discriminator's hidden units never fired. I fixed it with BatchNorm in the discriminator's hidden layers.

## Layout

```
common/data.py        Camelyon17-WILDS loaders -> (x, y, hospital); label subsets; synthetic data
common/models.py      ResNet-18 featurizer G_f, classifier G_y, gradient reversal, domain classifier G_d, lambda schedule
common/evaluation.py  shared accuracy / prediction / feature extraction
train.py              --method erm | dann   (one script, so both methods share every other detail)
evaluate.py           per-split + per-hospital accuracy, features.npz, most-confident-error grid
analysis/features.py  t-SNE coloured by hospital and label + hospital-prediction probe
sweep.py              the experiment grids: main, lambda, labels, adapt, simclr (3 seeds each)
aggregate.py          mean ± std over seeds -> runs/results.md and runs/results.csv
```

## Setup

```bash
conda create -n fai python=3.11 -y
conda activate fai
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install wilds scikit-learn matplotlib
```

The first real run downloads Camelyon17-WILDS (about 10 GB) into `data/`. The `--adapt`
extension also needs the unlabelled patches, a separate and larger download.

Smoke test with no download (takes about a minute):

```bash
python train.py --method dann --data synthetic --synthetic-n 400 --epochs 6 --num-workers 0
```

## Reproducing the experiments

| Experiment | Command |
|---|---|
| Main comparison (ERM vs DANN, 3 seeds) | `python sweep.py main` |
| λ sensitivity | `python sweep.py lambda` |
| Label efficiency (1%, 10%; 100% comes from `main`) | `python sweep.py labels` |
| DA extension (unlabelled test-hospital patches; not run for the results above) | `python sweep.py adapt` |
| SimCLR encoder: linear probe + fine-tune, 100/10/1% labels (needs `simclr_s0.5_e30.pth`) | `python sweep.py simclr` |
| Per-run eval, features, failure grid | `python evaluate.py runs/<run>` |
| t-SNE + hospital probe | `python analysis/features.py runs/erm_s0 runs/dann_lam1_s0` |
| Final table | `python aggregate.py` |

For a quick first real run, cap the steps per epoch:
`python train.py --method dann --epochs 2 --max-steps-per-epoch 500`.

**Stretch experiment (SimCLR + DANN).** The SimCLR side saves `Featurizer().state_dict()`
(from `common/models.py`) as e.g. `simclr.pt`, then:
`python train.py --method dann --init-featurizer simclr.pt` (or `--method erm` for plain fine-tuning).

## Design choices

* **Splits and model selection follow WILDS.** Training uses hospitals 0, 3 and 4. The checkpoint
  with the best accuracy on the OOD validation hospital (1) is kept, and its accuracy on the
  test hospital (2) is reported. `id_val` is held-out patches from the training hospitals,
  so `id_val − test` is the generalization gap.
* **Domain generalization setting (default).** G_d classifies the 3 source hospitals,
  using labelled source batches only. With `--adapt`, unlabelled hospital-2 patches are
  added as a 4th domain, and they pass only through G_f and G_d.
* **λ schedule.** λ_p = λ_max · (2 / (1 + e^(−10p)) − 1) with p = training progress
  (Ganin et al. 2016). `--lambda-schedule constant` is available as an ablation.
* **Gradient reversal.** `loss = L_y + L_d`. G_d minimises L_d normally, and the reversal
  layer multiplies the gradient flowing into G_f by −λ. This is the DANN min-max objective
  done in a single backward pass.
* **Optimiser.** SGD with momentum 0.9 and batch size 32, with mixed precision on.
  G_f and G_y use learning rate 1e-3 and weight decay 1e-2. G_d uses learning rate 1e-2 and
  weight decay 0 (`--disc-wd`; see below). ResNet-18 is trained from scratch
  (`--imagenet-init` is optional).
* **G_d architecture.** 512 → 1024 → 1024 → n_domains, with BatchNorm, ReLU and dropout 0.5
  in each hidden layer. The BatchNorm is needed (see below).
* **Precise BN before every evaluation.** BatchNorm statistics are recomputed over 200 training
  batches (`--bn-batches`, 0 = off) before each evaluation. Weights are not changed.
* **Monitoring DANN stability.** Each epoch logs `train_domain_acc` next to `domain_chance`
  (the majority-hospital share), plus `disc_weight_norm`. G_d at chance can mean it is fooled
  *or* that it is broken (see below); the weight norm and the hospital probe tell the two apart.
* **Label subsets** are stratified by hospital × label and depend only on `--subset-seed`,
  so every method fine-tunes on exactly the same patches.

## Things to watch for

* **Fooling G_d does not by itself mean the features are invariant.** In the synthetic smoke
  test, DANN's G_d stayed near chance during training, yet a fresh linear probe on the frozen
  features still identified the hospital perfectly. This is why `analysis/features.py`
  reports a separate probe (`source3`). It tests whether hospital
  information is actually removed, rather than only whether this one G_d can find it. The same
  pattern shows up on the real data (see Results).
* **Three silent failure modes**, all fixed in the code; every reported result uses the fixed
  version, and pre-fix runs are kept locally in `runs_old_bn_bug/` (not in the repo).
  1. *Noisy BatchNorm statistics.* The default running stats track only about the last 10
     batches. On Camelyon17's stain-varied batches, one checkpoint scored 62.6% or 97.6%
     in-distribution depending only on its BN state. Fixed by precise BN.
  2. *G_d weight decay.* With the shared 1e-2 weight decay at G_d's 10× learning rate, G_d's
     weights reached zero within one epoch. G_d then output the hospital prior (loss stuck at
     1.036), and DANN trained as ERM. Fixed with `--disc-wd 0`.
  3. *Dead G_d ReLUs.* The reversed gradient pushed features to where 97% of G_d's hidden
     units never fired, even at λ = 0.1, giving the same symptoms as (2). Fixed with BatchNorm
     in G_d's hidden layers.
* **Very short runs** (a few dozen steps) evaluate near chance, because BatchNorm's running
  statistics have not converged yet. Real runs have thousands of steps per epoch, so this
  doesn't arise there.
* **Variance across seeds** is large on Camelyon17. Always compare mean ± std over ≥ 3 seeds.

## Colour-jitter augmentation for ERM and DANN

To test whether stain colour is what limits transfer, ERM and DANN (λ = 0.3) were retrained with
colour-jitter augmentation (`--color-jitter`: brightness, contrast, saturation 0.2, hue 0.05), 3 seeds each:

| config | ID val | OOD val (H1) | test (H2) | hospital probe |
|---|---|---|---|---|
| ERM | 96.9 ± 0.4 | 81.2 ± 1.7 | 66.6 ± 5.0 | 81.1 |
| ERM + colour jitter | 96.7 ± 0.8 | 91.2 ± 0.6 | **87.9 ± 1.0** | 72.0 |
| DANN λ=0.3 | 97.5 ± 0.4 | 85.7 ± 2.3 | 66.4 ± 6.9 | 70.7 |
| DANN λ=0.3 + colour jitter | 96.8 ± 0.4 | 91.3 ± 1.1 | 86.5 ± 5.3 | 74.4 |

Colour jitter raises both by about 20 points, to the level of the frozen SimCLR encoder (86.8 ± 0.8);
DANN adds nothing on top of it. Reproduce with
`python train.py --method erm --color-jitter --name erm_cj_s0 --seed 0 --root <data dir>` and
`python train.py --method dann --lambda-max 0.3 --color-jitter --name dann_lam0.3_cj_s0 --seed 0 --root <data dir>`.
