"""
Standalone robustness test that works on ANY PyTorch CIFAR classifier (e.g. a model trained in your own notebook).
It measures test accuracy on clean images, with Gaussian noise, and under FGSM / PGD-10 attacks, and appends the results
to a CSV in the same format as robustness.py, so everybody's CSV files can be merged into one table and plot.

Use it in a notebook (needs only torch + torchvision; this file in the same folder):

    from robust_eval import evaluate_robustness
    for seed, model in [(0, model_s0), (42, model_s42), (100, model_s100)]:   # your 3 trained models (final epoch)
        evaluate_robustness(model, label="selfatt (adam)", seed=seed, out_csv="robust_selfatt.csv")

Requirements for `model`:
  * it takes a batch of NORMALISED images (N,3,32,32) and returns class logits (N,10), like in your training loop
  * it is the final-epoch model (load your saved weights first if needed)
Set mean/std to the SAME normalisation numbers you used for training (defaults = standard CIFAR-10 statistics).
Use label="selfatt (adam)" or "mha (adam)" so the merged table groups your seeds together.

Merge everybody's CSV files (also yours from robustness/robustness_runs.csv) into one table + plot:

    python robust_eval.py --merge robustness/robustness_runs.csv robust_selfatt.csv robust_mha.csv --out robustness_all
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
NOISE = [0.05, 0.10, 0.20]
EPS = [2 / 255, 4 / 255, 8 / 255]
EPS_LABEL = {2 / 255: "2/255", 4 / 255: "4/255", 8 / 255: "8/255"}


class _Normalized(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def _fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(F.cross_entropy(model(x), y), x)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def _pgd(model, x, y, eps, steps=10):
    alpha = 2.5 * eps / steps
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(F.cross_entropy(model(xa), y), xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()


def _conditions():
    c = [("clean", "clean", 0.0)]
    c += [("noise", f"noise {s:.2f}", s) for s in NOISE]
    c += [("fgsm", f"fgsm {EPS_LABEL[e]}", e) for e in EPS]
    c += [("pgd", f"pgd {EPS_LABEL[e]}", e) for e in EPS]
    return c


def evaluate_robustness(model, label, seed, out_csv, mean=CIFAR10_MEAN, std=CIFAR10_STD,
                        data_dir="./data", n=10000, device=None, dataset="cifar10"):
    """Tests `model` (takes normalised input) and appends one row per condition to out_csv. Returns {condition: acc}."""
    import torchvision
    import torchvision.transforms as T
    from torch.utils.data import DataLoader, Subset

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cls = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.CIFAR100
    test = cls(data_dir, train=False, download=True, transform=T.ToTensor())  # raw 0-1 pixels
    loader = DataLoader(Subset(test, range(min(n, len(test)))), 500, shuffle=False)

    net = _Normalized(model, mean, std).to(device).eval()
    torch.manual_seed(0)
    results = {}
    for kind, name, strength in _conditions():
        correct, seen = 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if kind == "noise":
                xa = (x + strength * torch.randn_like(x)).clamp(0, 1)
            elif kind == "fgsm":
                xa = _fgsm(net, x, y, strength)
            elif kind == "pgd":
                xa = _pgd(net, x, y, strength)
            else:
                xa = x
            with torch.no_grad():
                correct += (net(xa).argmax(1) == y).sum().item()
            seen += x.size(0)
        results[name] = 100.0 * correct / seen
        print(f"{label} seed {seed} | {name:12s} {results[name]:6.2f}%", flush=True)

    new_file = not os.path.exists(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "model", "dataset", "seed", "condition", "acc"])
        if new_file:
            w.writeheader()
        for name, acc in results.items():
            w.writerow(dict(run=f"{label}_seed{seed}", model=label, dataset=dataset, seed=seed, condition=name, acc=acc))
    return results


def merge(csv_files, out_dir):
    """Merges CSV files: writes <out_dir>/robustness_table.md (mean +- std over seeds) and robustness.png."""
    rows = []
    for p in csv_files:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    os.makedirs(out_dir, exist_ok=True)
    conds = [c[1] for c in _conditions()]
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["dataset"]), {}).setdefault(r["condition"], []).append(float(r["acc"]))
    lines = ["| Model | Dataset | n runs | " + " | ".join(conds) + " |", "|---|---|---|" + "---|" * len(conds)]
    for (model, dataset), cd in sorted(groups.items()):
        n = len(cd["clean"])
        cells = [f"{np.mean(cd[c]):.2f} ± {np.std(cd[c], ddof=1) if n > 1 else 0:.2f}" for c in conds]
        lines.append(f"| {model} | {dataset} | {n} | " + " | ".join(cells) + " |")
    with open(os.path.join(out_dir, "robustness_table.md"), "w") as f:
        f.write("\n".join(lines) + "\nAccuracy (%) mean ± std over seeds; final-epoch models; white-box attacks.\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    panels = [("Gaussian noise (std)", [f"noise {s:.2f}" for s in NOISE], [0] + NOISE),
              ("FGSM (epsilon /255)", [f"fgsm {EPS_LABEL[e]}" for e in EPS], [0, 2, 4, 8]),
              ("PGD-10 (epsilon /255)", [f"pgd {EPS_LABEL[e]}" for e in EPS], [0, 2, 4, 8])]
    for a, (title, names, xs) in zip(ax, panels):
        for (model, dataset), cd in sorted(groups.items()):
            if dataset != "cifar10":
                continue
            a.plot(xs, [np.mean(cd["clean"])] + [np.mean(cd[c]) for c in names], marker="o", label=model)
        a.set_title(title)
        a.set_xlabel("strength")
        a.set_ylabel("test accuracy (%)")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "robustness.png"), dpi=200)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--merge", nargs="+", required=True, help="CSV files to merge")
    p.add_argument("--out", default="robustness_all")
    a = p.parse_args()
    merge(a.merge, a.out)
