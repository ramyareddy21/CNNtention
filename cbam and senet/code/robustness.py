"""
Robustness test for models trained with train_cifar10_se.py: Gaussian noise + FGSM + PGD on the CIFAR test set.
No training. It loads each run's checkpoint (last.pt = final epoch by default) and measures accuracy under:

  clean                      the normal test images
  noise s=0.05/0.10/0.20     Gaussian noise (std s on the 0-1 pixel scale), clipped to [0,1]
  fgsm  e=2/4/8 (/255)       one-step adversarial attack (white-box, on the model itself)
  pgd   e=2/4/8 (/255)       10-step adversarial attack (stronger)

Usage (from the project folder, after the jobs finished):
    python robustness.py --runs "runs/baseline_sgd_seed*" "runs/cbam_adam_seed*_auth" "runs/se_adam_seed*_auth"
Options: --ckpt last|best   --n 10000 (number of test images)   --out robustness
Outputs in <out>/: robustness_runs.csv (one row per run and condition), robustness_table.md (mean +- std over seeds),
robustness.png (accuracy vs strength).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from train_cifar10_se import DATASETS, ResNetCifar

NOISE = [0.05, 0.10, 0.20]
EPS = [2 / 255, 4 / 255, 8 / 255]
EPS_LABEL = {2 / 255: "2/255", 4 / 255: "4/255", 8 / 255: "8/255"}


class Normalized(nn.Module):
    """Wraps a model so it takes raw 0-1 pixels (attacks work in pixel space)."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def fgsm(model, x, y, eps):
    x = x.clone().requires_grad_(True)
    loss = F.cross_entropy(model(x), y)
    (g,) = torch.autograd.grad(loss, x)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps, steps=10):
    alpha = 2.5 * eps / steps
    xa = (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)
    for _ in range(steps):
        xa = xa.clone().requires_grad_(True)
        loss = F.cross_entropy(model(xa), y)
        (g,) = torch.autograd.grad(loss, xa)
        xa = xa.detach() + alpha * g.sign()
        xa = torch.min(torch.max(xa, x - eps), x + eps).clamp(0, 1)
    return xa.detach()


def conditions():
    c = [("clean", "clean", 0.0)]
    c += [("noise", f"noise {s:.2f}", s) for s in NOISE]
    c += [("fgsm", f"fgsm {EPS_LABEL[e]}", e) for e in EPS]
    c += [("pgd", f"pgd {EPS_LABEL[e]}", e) for e in EPS]
    return c


def accuracy(model, loader, device, kind, strength):
    correct, seen = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if kind == "noise":
            xa = (x + strength * torch.randn_like(x)).clamp(0, 1)
        elif kind == "fgsm":
            xa = fgsm(model, x, y, strength)
        elif kind == "pgd":
            xa = pgd(model, x, y, strength)
        else:
            xa = x
        with torch.no_grad():
            correct += (model(xa).argmax(1) == y).sum().item()
        seen += x.size(0)
    return 100.0 * correct / seen


def load_run(path, ckpt, device):
    with open(os.path.join(path, "results.json")) as f:
        r = json.load(f)
    name = r.get("model", "baseline")
    name = "baseline" if name == "resnet20" else name
    dataset = r.get("dataset", "cifar10")
    _, nc, mean, std = DATASETS[dataset]
    net = ResNetCifar(num_classes=nc, attention=name)
    ck = torch.load(os.path.join(path, f"{ckpt}.pt"), map_location="cpu")
    net.load_state_dict(ck["model"] if "model" in ck else ck)
    model = Normalized(net, mean, std).to(device).eval()
    label = f"{name} ({r.get('optimizer', 'sgd')})"
    return model, label, dataset, r.get("seed", -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="run folders or glob patterns")
    p.add_argument("--ckpt", choices=["last", "best"], default="last")
    p.add_argument("--n", type=int, default=10000, help="number of test images to use")
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="robustness")
    args = p.parse_args()

    dirs = sorted({d for pat in args.runs for d in glob.glob(pat) if os.path.exists(os.path.join(d, "results.json"))})
    if not dirs:
        raise SystemExit("No run folders with results.json found. Check the --runs patterns.")
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    rows = []
    for d in dirs:
        model, label, dataset, seed = load_run(d, args.ckpt, device)
        cls = getattr(torchvision.datasets, DATASETS[dataset][0])
        test = cls(args.data, train=False, download=True, transform=T.ToTensor())
        test = Subset(test, range(min(args.n, len(test))))
        loader = DataLoader(test, 500, shuffle=False, num_workers=2)
        print(f"== {d}: {label}, {dataset}, seed {seed}", flush=True)
        for kind, name, strength in conditions():
            acc = accuracy(model, loader, device, kind, strength)
            rows.append(dict(run=d, model=label, dataset=dataset, seed=seed, condition=name, acc=acc))
            print(f"   {name:12s} {acc:6.2f}%", flush=True)

    with open(os.path.join(args.out, "robustness_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "model", "dataset", "seed", "condition", "acc"])
        w.writeheader()
        w.writerows(rows)

    conds = [c[1] for c in conditions()]
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], r["dataset"]), {}).setdefault(r["condition"], []).append(r["acc"])
    lines = ["| Model | Dataset | n runs | " + " | ".join(conds) + " |", "|---|---|---|" + "---|" * len(conds)]
    for (model, dataset), cd in sorted(groups.items()):
        n = len(cd["clean"])
        cells = [f"{np.mean(cd[c]):.2f} ± {np.std(cd[c], ddof=1) if n > 1 else 0:.2f}" for c in conds]
        lines.append(f"| {model} | {dataset} | {n} | " + " | ".join(cells) + " |")
    with open(os.path.join(args.out, "robustness_table.md"), "w") as f:
        f.write("\n".join(lines) + "\nAccuracy (%) mean ± std over seeds; final-epoch models; white-box attacks.\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing, skipping plot")
        return
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    panels = [("Gaussian noise (std)", [f"noise {s:.2f}" for s in NOISE], [0] + NOISE),
              ("FGSM (epsilon /255)", [f"fgsm {EPS_LABEL[e]}" for e in EPS], [0, 2, 4, 8]),
              ("PGD-10 (epsilon /255)", [f"pgd {EPS_LABEL[e]}" for e in EPS], [0, 2, 4, 8])]
    for a, (title, names, xs) in zip(ax, panels):
        for (model, dataset), cd in sorted(groups.items()):
            if dataset != "cifar10":
                continue
            ys = [np.mean(cd["clean"])] + [np.mean(cd[c]) for c in names]
            a.plot(xs, ys, marker="o", label=model)
        a.set_title(title)
        a.set_xlabel("strength")
        a.set_ylabel("test accuracy (%)")
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "robustness.png"), dpi=200)


if __name__ == "__main__":
    main()
