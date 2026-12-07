"""
CIFAR-10 / CIFAR-100 training for ResNet-20 and ResNet-20 + attention (--dataset cifar10|cifar100) (CNNtention-style), one script for all four models.

    --model baseline   plain ResNet-20
    --model selfatt    attention after each of the 3 stages: self-attention (1x1-conv Q/K/V), weighted residual
    --model mha        attention after each of the 3 stages: 8-head self-attention, weighted residual
    --model cbam       attention after each of the 3 stages: CBAM (reduction ratio 16), plain residual

Placement and residuals follow the CNNtention paper's text (attention between the feature extractors, with a residual
connection; SelfAtt/MHA use a learnable weight that starts at 0). This is our own implementation written from the
paper's description, not the authors' code, so small details may differ.

Training recipe (same for every model, from Table 1 of the paper): SGD momentum 0.9, lr 0.1, weight decay 1e-4,
batch 128, 182 epochs, lr / 10 at epochs 91 and 136, 45k/5k train/val split, flip + random-crop augmentation.
If --epochs is not 182, the two lr drops move to 50% and 75% of the epochs.

Usage:
    python train_cifar10.py --check                                 # quick CPU test of all four models (seconds)
    python train_cifar10.py --model cbam --epochs 182 --seed 0
    python train_cifar10.py --model cbam --out runs/cbam_seed0 --plot-only     # redraw plots from results.json

Outputs in <out>/: results.json, curves.png, summary.md, best.pt, last.pt.
Every epoch is saved to last.pt. If the job is cut off, run the same command again and it resumes.
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

MEAN = (0.4914, 0.4822, 0.4465)  # standard per-channel CIFAR-10 statistics
STD = (0.2470, 0.2435, 0.2616)
DATASETS = {  # name -> (torchvision class name, number of classes, per-channel mean, per-channel std)
    "cifar10": ("CIFAR10", 10, MEAN, STD),
    "cifar100": ("CIFAR100", 100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}

# Test accuracy (%) reported in the CNNtention paper (Table 3), for reference lines only.
# Note: the paper tuned the attention models separately (e.g. CBAM used Adam), we use one SGD recipe for all.
PAPER_ACC = {"baseline": 90.96, "selfatt": 91.44, "mha": 91.06, "cbam": 91.32}


# ----------------------------------------------------------------------------- attention modules
class CBAM(nn.Module):
    """Channel attention (shared MLP on avg- and max-pooled features) then spatial attention (7x7 conv)."""

    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(c // reduction, 1)
        self.mlp = nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.Linear(hidden, c))
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        b, c, _, _ = x.shape
        channel = torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3))))
        x = x * channel.view(b, c, 1, 1)
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(s))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (Hu et al.): global average pool -> small MLP (reduction r) -> sigmoid -> rescale channels.
    Same placement, reduction ratio (16) and plain residual as our CBAM, so the two are directly comparable."""

    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(c // reduction, 1)
        self.fc = nn.Sequential(nn.Linear(c, hidden), nn.ReLU(), nn.Linear(hidden, c))

    def forward(self, x):
        b, c, _, _ = x.shape
        gate = torch.sigmoid(self.fc(x.mean((2, 3))))
        return x * gate.view(b, c, 1, 1)


class SelfAttention2d(nn.Module):
    """Single-head self-attention over spatial positions. Q, K, V come from 1x1 convs.
    No 1/sqrt(d) scaling (the paper omits it), so scale=1.0."""

    def __init__(self, c):
        super().__init__()
        self.q = nn.Conv2d(c, c, 1)
        self.k = nn.Conv2d(c, c, 1)
        self.v = nn.Conv2d(c, c, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (f(x).flatten(2).transpose(1, 2).unsqueeze(1) for f in (self.q, self.k, self.v))  # (b,1,N,c)
        out = F.scaled_dot_product_attention(q, k, v, scale=1.0)
        return out.squeeze(1).transpose(1, 2).reshape(b, c, h, w)


class MultiHeadAttention2d(nn.Module):
    """8-head self-attention over spatial positions (standard scaled dot-product attention)."""

    def __init__(self, c, heads=8):
        super().__init__()
        self.mha = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)  # (b, N, c)
        out, _ = self.mha(t, t, t, need_weights=False)
        return out.transpose(1, 2).reshape(b, c, h, w)


class AttnResidual(nn.Module):
    """out = attn(x) + x, or out = w * attn(x) + x with a learnable w that starts at 0 (weighted residual)."""

    def __init__(self, attn, weighted):
        super().__init__()
        self.attn = attn
        self.w = nn.Parameter(torch.zeros(1)) if weighted else None

    def forward(self, x):
        y = self.attn(x)
        if self.w is not None:
            y = self.w * y
        return y + x


def make_attention(kind, c):
    if kind == "baseline":
        return nn.Identity()
    if kind == "cbam":
        return AttnResidual(CBAM(c, 16), weighted=False)
    if kind == "se":
        return AttnResidual(SEBlock(c, 16), weighted=False)
    if kind == "selfatt":
        return AttnResidual(SelfAttention2d(c), weighted=True)
    if kind == "mha":
        return AttnResidual(MultiHeadAttention2d(c, 8), weighted=True)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- ResNet-20
class BasicBlock(nn.Module):
    """Two 3x3 convs + shortcut. When the shape changes the shortcut is parameter-free
    (subsample + zero-pad channels), as in the original paper's CIFAR experiments."""

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride = stride
        self.extra = planes - in_planes

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        shortcut = x
        if self.stride != 1 or self.extra != 0:
            shortcut = x[:, :, ::self.stride, ::self.stride]
            shortcut = F.pad(shortcut, (0, 0, 0, 0, self.extra // 2, self.extra - self.extra // 2))
        return F.relu(out + shortcut)


class ResNetCifar(nn.Module):
    """ResNet-(6n+2); n=3 is ResNet-20. Three stages (16, 32, 64 filters). With attention != 'baseline',
    an attention block sits after each stage: stage1 -> attn1 -> stage2 -> attn2 -> stage3 -> attn3."""

    def __init__(self, n=3, num_classes=10, attention="baseline"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        stages, in_planes = [], 16
        for planes, stride in [(16, 1), (32, 2), (64, 2)]:
            blocks = []
            for i in range(n):
                blocks.append(BasicBlock(in_planes, planes, stride if i == 0 else 1))
                in_planes = planes
            stages.append(nn.Sequential(*blocks))
        self.stage1, self.stage2, self.stage3 = stages
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():  # initialise the backbone only (attention modules keep their own defaults)
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
        self.att1 = make_attention(attention, 16)
        self.att2 = make_attention(attention, 32)
        self.att3 = make_attention(attention, 64)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.att1(self.stage1(x))
        x = self.att2(self.stage2(x))
        x = self.att3(self.stage3(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- data
def get_loaders(data_dir, batch_size, workers, val_size=10000, split_seed=0, dataset="cifar10"):
    cls_name, _, mean, std = DATASETS[dataset]
    cls = getattr(torchvision.datasets, cls_name)
    train_tf = T.Compose([T.RandomHorizontalFlip(0.5), T.RandomCrop(32, padding=4),
                          T.ToTensor(), T.Normalize(mean, std)])
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_aug = cls(data_dir, train=True, download=True, transform=train_tf)
    train_plain = cls(data_dir, train=True, download=True, transform=eval_tf)
    test_set = cls(data_dir, train=False, download=True, transform=eval_tf)

    # Fixed split (default 40k train / 10k validation): same for every seed and every model, so runs are comparable
    idx = np.random.RandomState(split_seed).permutation(50000)
    train_idx, val_idx = idx[:50000 - val_size], idx[50000 - val_size:]

    kw = dict(num_workers=workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size, shuffle=True, **kw)
    test_loader = DataLoader(test_set, 500, shuffle=False, **kw)
    if val_size == 0:  # train on all 50k; there is no validation set, so "val" is the test set (as in the authors' notebooks)
        print("NOTE: --val-size 0: training on all 50,000 images; the 'validation' numbers are the test set.")
        return train_loader, test_loader, test_loader
    val_loader = DataLoader(Subset(train_plain, val_idx), 500, shuffle=False, **kw)
    return train_loader, val_loader, test_loader


# ----------------------------------------------------------------------------- train / eval
def run_epoch(model, loader, device, optimizer=None, clip=0.0):
    """One pass over loader. Trains if optimizer is given, otherwise evaluates.
    clip > 0 caps the gradient norm. Stops with an error if the training loss becomes NaN/inf."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Training diverged: loss is {loss.item()}. "
                                       "Try --clip-grad 1.0 or a smaller --lr.")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            seen += x.size(0)
    return total_loss / seen, 100.0 * correct / seen


# ----------------------------------------------------------------------------- plots + summary
def model_name(r):
    name = r.get("model", "baseline")
    return "baseline" if name == "resnet20" else name


def make_plots(r, out):
    """Saves curves.png: error and loss curves (like Figure 1 of the CNNtention paper)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed, skipping plots (pip install matplotlib)")
        return
    name = model_name(r)
    h = r["history"]
    ep = [x["epoch"] for x in h]
    drops = r.get("milestones") or [int(r["epochs"] * 0.5), int(r["epochs"] * 0.75)]
    title = "ResNet-20" if name == "baseline" else f"ResNet-20 + {name}"

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [100 - x["train_acc"] for x in h], label="train error", color="tab:blue")
    ax[0].plot(ep, [100 - x["val_acc"] for x in h], label="validation error", color="tab:green")
    ax[0].plot(ep, [100 - x["test_acc"] for x in h], label="test error", color="tab:red")
    if name in PAPER_ACC and r.get("dataset", "cifar10") == "cifar10":
        ax[0].axhline(100 - PAPER_ACC[name], color="gray", linestyle=":",
                      label=f"paper test error ({100 - PAPER_ACC[name]:.2f}%)")
    ax[0].set_ylim(0, 40)
    ax[0].set_ylabel("error (%)")
    ax[0].set_title(f"{title} on {r.get('dataset', 'cifar10').upper().replace('CIFAR', 'CIFAR-')}: error")

    ax[1].plot(ep, [x["train_loss"] for x in h], label="train loss", color="tab:blue")
    ax[1].plot(ep, [x["val_loss"] for x in h], label="validation loss", color="tab:green")
    ax[1].plot(ep, [x["test_loss"] for x in h], label="test loss", color="tab:red")
    ax[1].set_ylabel("cross-entropy loss")
    ax[1].set_title(f"{title} on {r.get('dataset', 'cifar10').upper().replace('CIFAR', 'CIFAR-')}: loss")

    for a in ax:
        for d in drops:
            a.axvline(d, color="black", linestyle="--", alpha=0.3)  # learning-rate drops
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "curves.png"), dpi=200)
    plt.close(fig)


def write_summary(r, out):
    """Saves summary.md: one table row for the report."""
    name = model_name(r)
    paper = f"{PAPER_ACC[name]:.2f}" if (name in PAPER_ACC and r.get("dataset", "cifar10") == "cifar10") else "-"
    lines = [
        f"Dataset: {r.get('dataset', 'cifar10')}",
        "",
        "| Model | Optimizer | Params | Epochs run | Seed | Final test acc (%) | Final test error (%) | Best-val ckpt test acc (%) | Paper test acc (%) | Train time (min) | s/epoch |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        f"| {name} | {r.get('optimizer', 'sgd')} | {r['params']:,} | {r.get('epochs_run', r['epochs'])} | {r['seed']} | {r['final_epoch_test_acc']:.2f} | "
        f"{r['final_epoch_test_error']:.2f} | {r['best_val_ckpt_test_acc']:.2f} | {paper} | "
        f"{r['total_train_seconds'] / 60:.1f} | {r['avg_seconds_per_epoch']:.1f} |",
        "",
        "Paper numbers are from CNNtention Table 3 (the authors tuned each model separately; we use one shared recipe for all). "
        + (f"'Epochs run' is where training ended (early stopping on {r.get('stop_on', 'val')} accuracy, patience {r['patience']}; best checkpoint chosen on the same); final test acc is measured at that epoch."
           if r.get("patience", 0) > 0 else "No early stopping: all epochs were trained and the final-epoch test accuracy is reported.")
        + (f" Gradient clipping (max norm {r['clip_grad']}) was used for this run." if r.get("clip_grad", 0) > 0 else ""),
    ]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ----------------------------------------------------------------------------- main
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def check_models():
    """Builds all four models, runs one forward+backward pass on random data (CPU, takes seconds)."""
    for name in ["baseline", "cbam", "se", "selfatt", "mha"]:
        for ds, (_, nc, _, _) in DATASETS.items():
            model = ResNetCifar(num_classes=nc, attention=name)
            x = torch.randn(4, 3, 32, 32)
            out = model(x)
            out.sum().backward()
            assert out.shape == (4, nc), out.shape
            print(f"{name:9s} {ds:9s} OK | parameters: {count_params(model):,} | output {tuple(out.shape)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "selfatt", "mha", "cbam", "se"], default="baseline")
    p.add_argument("--epochs", type=int, default=182)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    p.add_argument("--out", default=None, help="results folder (default: runs/<model>_<optimizer>_seed<seed>)")
    p.add_argument("--data", default="./data", help="where CIFAR-10 is downloaded")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4, help="Adam default 5e-4 (use 0.1 for --optimizer sgd)")
    p.add_argument("--wd", type=float, default=1e-3, help="weight decay (Adam default 1e-3; use 1e-4 for sgd)")
    p.add_argument("--milestones", default="91,115", help="epochs where the learning rate is divided by 10")
    p.add_argument("--val-size", type=int, default=10000, help="validation images taken from the 50k training set")
    p.add_argument("--stop-on", choices=["val", "test"], default="val",
                   help="which accuracy early stopping / best checkpoint watches (test = authors' notebooks; leaks the test set)")
    p.add_argument("--patience", type=int, default=0, help="early stopping on validation accuracy (0 = off, the default: train all epochs)")
    p.add_argument("--clip-grad", type=float, default=0.0, help="max gradient norm (0 = off). Use 1.0 if a run diverges")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--check", action="store_true", help="quick CPU test of all four models, no training")
    p.add_argument("--plot-only", action="store_true", help="skip training; redraw plots/summary from <out>/results.json")
    args = p.parse_args()

    if args.check:
        check_models()
        return

    ds_tag = "" if args.dataset == "cifar10" else f"_{args.dataset}"
    out = args.out or f"runs/{args.model}_{args.optimizer}{ds_tag}_seed{args.seed}"
    os.makedirs(out, exist_ok=True)
    if args.plot_only:
        with open(os.path.join(out, "results.json")) as f:
            r = json.load(f)
        make_plots(r, out)
        write_summary(r, out)
        return

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    if device.type == "cpu":
        print("WARNING: no GPU found. Training will be very slow.")

    train_loader, val_loader, test_loader = get_loaders(args.data, args.batch_size, args.workers, args.val_size, dataset=args.dataset)
    model = ResNetCifar(num_classes=DATASETS[args.dataset][1], attention=args.model).to(device)
    print(f"dataset: {args.dataset} | model: {args.model} | parameters: {count_params(model):,} | device: {device}")

    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)  # plain Adam (L2 weight decay), not AdamW
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
    milestones = [int(m) for m in args.milestones.split(",")]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    print(f"optimizer: {args.optimizer} lr={args.lr} wd={args.wd} | epochs: up to {args.epochs} | lr drops at epochs: {milestones} | "
          f"val images: {args.val_size} | early-stop patience: {args.patience} on {args.stop_on} | "
          f"clip: {args.clip_grad} | output: {out}")

    history, start_epoch, best_val, bad_epochs, stopped_early = [], 0, -1.0, 0, False
    last_path = os.path.join(out, "last.pt")
    if os.path.exists(last_path):  # resume after a cut-off
        ck = torch.load(last_path, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, start_epoch, best_val = ck["history"], ck["epoch"], ck["best_val"]
        bad_epochs, stopped_early = ck.get("bad_epochs", 0), ck.get("stopped_early", False)
        print(f"Resuming from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        if stopped_early:
            break
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = run_epoch(model, train_loader, device, optimizer, args.clip_grad)
        va_loss, va_acc = run_epoch(model, val_loader, device)
        te_loss, te_acc = run_epoch(model, test_loader, device)
        scheduler.step()

        history.append(dict(epoch=epoch + 1, lr=lr, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, test_loss=te_loss, test_acc=te_acc,
                            seconds=time.time() - t0))
        print(f"epoch {epoch + 1:3d}/{args.epochs} | lr {lr:.4f} | train {tr_acc:5.2f}% | "
              f"val {va_acc:5.2f}% | test {te_acc:5.2f}% | {time.time() - t0:.0f}s", flush=True)

        watch = te_acc if args.stop_on == "test" else va_acc
        if watch > best_val:  # keep the checkpoint with the best watched accuracy (validation, or test if --stop-on test)
            best_val = watch
            bad_epochs = 0
            torch.save(model.state_dict(), os.path.join(out, "best.pt"))
        else:
            bad_epochs += 1
        if args.patience > 0 and bad_epochs >= args.patience:
            stopped_early = True
            print(f"Early stopping at epoch {epoch + 1}: {args.stop_on} accuracy has not improved for {args.patience} epochs", flush=True)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), history=history,
                        epoch=epoch + 1, best_val=best_val, bad_epochs=bad_epochs,
                        stopped_early=stopped_early), last_path)
        if stopped_early:
            break

    final = history[-1]
    model.load_state_dict(torch.load(os.path.join(out, "best.pt"), map_location=device))
    _, best_ckpt_test_acc = run_epoch(model, test_loader, device)

    results = dict(model=args.model, dataset=args.dataset, seed=args.seed, epochs=args.epochs, clip_grad=args.clip_grad,
                   optimizer=args.optimizer, lr=args.lr, weight_decay=args.wd, milestones=milestones,
                   val_size=args.val_size, patience=args.patience, stop_on=args.stop_on, epochs_run=len(history),
                   stopped_early=stopped_early, params=count_params(model),
                   final_epoch_test_acc=final["test_acc"], final_epoch_test_error=100 - final["test_acc"],
                   best_val_ckpt_test_acc=best_ckpt_test_acc, best_val_acc=best_val,
                   total_train_seconds=sum(h["seconds"] for h in history),
                   avg_seconds_per_epoch=float(np.mean([h["seconds"] for h in history])),
                   history=history)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    make_plots(results, out)
    write_summary(results, out)
    print(f"\nDONE | {args.model} | final-epoch test acc: {final['test_acc']:.2f}% | "
          f"best-val checkpoint test acc: {best_ckpt_test_acc:.2f}%")


if __name__ == "__main__":
    main()
