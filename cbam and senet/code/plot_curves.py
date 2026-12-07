"""
Test error per epoch (seed 0, CIFAR-10) for all five models in one figure.

Reads:
  your three runs   runs/<folder>/results.json            (baseline, CBAM, SE-Net)
  self-attention    test_err_self_att_cifar10_seed0.csv   (columns: epoch,test_err  in percent)
  MHA               test_err_mha_cifar10_seed0.csv        (columns: epoch,test_err in percent; a training log .txt also works)

Usage (project folder; the two teammate files copied next to this script):
    python plot_curves.py
Options: --selfatt FILE --mha FILE --out curves_all.png
Output: curves_all.png (left: all epochs, right: zoom on the end of training) and a printed check of each final error.
"""
import argparse
import csv
import json
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [("Baseline (SGD)", "runs/baseline_sgd_seed0"),
        ("CBAM (Adam)", "runs/cbam_adam_seed0_auth"),
        ("SE-Net (Adam)", "runs/se_adam_seed0_auth")]


def from_results(folder):
    with open(f"{folder}/results.json") as f:
        hist = json.load(f)["history"]
    return [100 - h["test_acc"] for h in hist]


def from_csv(path):
    with open(path) as f:
        return [float(r["test_err"]) for r in csv.DictReader(f)]


def from_log(path):
    errs = {}
    with open(path) as f:
        for line in f:
            m = re.search(r"epoch\s+(\d+)\s*\|.*?test\s+([\d.]+)%", line)
            if m:
                errs[int(m.group(1))] = 100 - float(m.group(2))
    return [errs[k] for k in sorted(errs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--selfatt", default="test_err_self_att_cifar10_seed0.csv")
    p.add_argument("--mha", default="test_err_mha_cifar10_seed0.csv")
    p.add_argument("--out", default="curves_all.png")
    a = p.parse_args()

    curves = {name: from_results(folder) for name, folder in RUNS}
    curves["Self-attention (Adam)"] = from_csv(a.selfatt)
    curves["MHA (Adam)"] = from_csv(a.mha) if a.mha.endswith(".csv") else from_log(a.mha)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, err in curves.items():
        ep = range(1, len(err) + 1)
        print(f"{name:22s} epochs {len(err):3d} | final test error {err[-1]:.2f}% (acc {100 - err[-1]:.2f}%)")
        ax[0].plot(ep, err, label=name, linewidth=1.2)
        ax[1].plot(ep, err, label=name, linewidth=1.2)
    ax[0].set_ylim(5, 30)
    ax[0].set_title("Test error per epoch (seed 0, CIFAR-10)")
    ax[1].set_xlim(90, 182)
    ax[1].set_ylim(8, 10.5)
    ax[1].set_title("Zoom: epochs 90-182")
    for x in ax:
        x.set_xlabel("epoch")
        x.set_ylabel("test error (%)")
        x.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
