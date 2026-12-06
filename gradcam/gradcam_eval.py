"""
Standalone Grad-CAM for ANY PyTorch CIFAR/MNIST classifier (e.g. a model trained in your own notebook).
Each person runs it on their own model; it saves the heatmaps for a fixed set of test images to a small .npz
file. One person then merges everybody's .npz files into one comparison figure (original image + one heatmap
per model), like the CNNtention paper's figure. Nobody needs to share model weights or model code.

Use it in a notebook (needs only torch + torchvision + matplotlib; this file in the same folder):

    from gradcam_eval import run_gradcam
    model.eval()                                   # your final-epoch seed-0 model (load your saved weights first)
    run_gradcam(model, layer=model.att3, label="MHA", out_file="gradcam_mha.npz", data_dir=".")

Requirements:
  * `model` takes a batch of NORMALISED images (N,3,32,32) and returns class logits, like in your training loop
  * `layer` is the module whose output feature maps are used: the LAST attention module (e.g. model.att3).
    For the plain baseline, use its last residual block (e.g. model.layer3[-1] or model.stage3[-1]).
  * mean/std = the SAME normalisation you used for training (defaults = standard CIFAR-10 statistics).
    For MNIST without normalisation: dataset="mnist", mean=None, std=None.
  * Everybody must use the SAME images: keep the default (the authors' 8 + the first test image of each class,
    18 images) and the same per_class, so the rows line up.

Merge everybody's files into one figure (run from the folder with the dataset):

    python gradcam_eval.py --merge gradcam_baseline.npz gradcam_selfatt.npz gradcam_mha.npz \
                                   gradcam_cbam.npz gradcam_senet.npz --out gradcam_all --data_dir .
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
# test images the CNNtention authors showed (dog 7662, bird 2127, ...) plus their other saved examples
AUTHOR_INDICES = [7662, 2127, 8638, 8548, 8630, 250, 7838, 3728]
MNIST_AUTHOR_INDICES = [4228, 7, 497, 737, 1129, 5029]


def default_indices(test_set, dataset="cifar10", per_class=1):
    """The authors' images, then the first `per_class` test images of every class (a fixed rule, not hand-picked).
    Everybody gets the same list because the test set is always in the same order."""
    authors = AUTHOR_INDICES if dataset == "cifar10" else MNIST_AUTHOR_INDICES
    targets = getattr(test_set, "targets", None)
    labels = [int(t) for t in targets] if targets is not None else [int(test_set[i][1]) for i in range(len(test_set))]
    extra, count = [], {}
    for i, y in enumerate(labels):
        if count.get(y, 0) < per_class:
            count[y] = count.get(y, 0) + 1
            if i not in authors:
                extra.append(i)
        if len(count) == 10 and all(c >= per_class for c in count.values()):
            break
    return authors + sorted(extra, key=lambda i: (labels[i], i))


def _test_set(dataset, data_dir):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if dataset == "cifar10" else torchvision.datasets.MNIST
    return cls(data_dir, train=False, download=True)      # raw PIL images, no transform


def _to_tensor(img):
    a = np.asarray(img, dtype=np.float32) / 255.0          # (H,W) or (H,W,3), 0-1
    t = torch.from_numpy(a)
    return t.unsqueeze(0) if t.ndim == 2 else t.permute(2, 0, 1)   # (C,H,W)


def gradcam(model, x, target, layer):
    """Grad-CAM heatmap (H,W) in 0-1 for one image x (1,C,H,W) and class `target`; also returns the prediction."""
    store = {}

    def save_activation(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    hook = layer.register_forward_hook(save_activation)
    model.zero_grad()
    scores = model(x)
    scores[0, target].backward()
    hook.remove()

    act, grad = store["act"][0], store["grad"][0]           # (channels, h, w)
    weights = grad.mean(dim=(1, 2))                         # one weight per channel
    cam = F.relu((weights[:, None, None] * act).sum(0))
    cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), scores.argmax(1).item()


def run_gradcam(model, layer, label, out_file, mean=CIFAR10_MEAN, std=CIFAR10_STD, indices=None,
                dataset="cifar10", data_dir="./data", device=None, test_set=None, per_class=1):
    """Computes Grad-CAM (for the TRUE class) on fixed test images and saves them to out_file (.npz).
    Default images: the authors' 8 examples + the first `per_class` test image(s) of every class."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    test_set = test_set if test_set is not None else _test_set(dataset, data_dir)
    indices = indices or default_indices(test_set, dataset, per_class)
    model = model.to(device).eval()

    cams, preds, labels = [], [], []
    for idx in indices:
        img, y = test_set[idx]
        x = _to_tensor(img)
        if mean is not None:
            x = (x - torch.tensor(mean).view(-1, 1, 1)) / torch.tensor(std).view(-1, 1, 1)
        cam, pred = gradcam(model, x.unsqueeze(0).to(device), y, layer)
        cams.append(cam); preds.append(pred); labels.append(y)
        print(f"{label} | image {idx}: label {y}, pred {pred}", flush=True)

    np.savez_compressed(out_file, label=label, dataset=dataset, indices=np.array(indices),
                        cams=np.stack(cams).astype(np.float16), preds=np.array(preds), labels=np.array(labels))
    print("saved", out_file)


def merge(npz_files, out_dir, data_dir="./data", test_set=None, smooth=False, alpha=0.5, size=3.2, rows_per_figure=6):
    """Saves one figure per image (original + one heatmap per model) and combined figures of `rows_per_figure`
    images each (gradcam_<dataset>_all_1.png, _all_2.png, ...) to out_dir.
    The images are only 32x32 pixels: smooth=False shows the real pixels as square blocks; smooth=True blurs them
    smooth; alpha sets how strongly the heatmap covers the photo; size is the width of each panel in inches."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [np.load(p, allow_pickle=False) for p in npz_files]
    dataset = str(runs[0]["dataset"])
    indices = [int(i) for i in runs[0]["indices"]]
    for r, p in zip(runs, npz_files):
        if [int(i) for i in r["indices"]] != indices or str(r["dataset"]) != dataset:
            raise ValueError(f"{p} used different images or dataset: everybody must use the same images")
    test_set = test_set if test_set is not None else _test_set(dataset, data_dir)
    name = (lambda c: CIFAR10_CLASSES[c]) if dataset == "cifar10" else str
    interp = "bicubic" if smooth else "nearest"
    ncol = len(runs) + 1
    os.makedirs(out_dir, exist_ok=True)

    def draw_row(ax_row, row):
        idx = indices[row]
        img, y = test_set[idx]
        rgb = np.asarray(img, dtype=np.float32) / 255.0
        cmap = "gray" if rgb.ndim == 2 else None
        ax_row[0].imshow(rgb, cmap=cmap, interpolation=interp)
        ax_row[0].set_title(f"image {idx}\nlabel: {name(y)}", fontsize=12)
        for a, r in zip(ax_row[1:], runs):
            pred = int(r["preds"][row])
            a.imshow(rgb, cmap=cmap, interpolation=interp)
            a.imshow(r["cams"][row].astype(np.float32), cmap="jet", alpha=alpha, vmin=0, vmax=1, interpolation=interp)
            a.set_title(f"{str(r['label'])}\npred: {name(pred)}" + ("" if pred == y else "  (wrong)"), fontsize=12)
        for a in ax_row:
            a.axis("off")

    for row, idx in enumerate(indices):                       # one figure per image
        fig, ax = plt.subplots(1, ncol, figsize=(size * ncol, size + 0.6), squeeze=False)
        draw_row(ax[0], row)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"gradcam_{dataset}_{idx}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    for k, start in enumerate(range(0, len(indices), rows_per_figure), start=1):   # combined figures
        rows = list(range(start, min(start + rows_per_figure, len(indices))))
        fig, ax = plt.subplots(len(rows), ncol, figsize=(size * ncol, (size + 0.5) * len(rows)), squeeze=False)
        for i, row in enumerate(rows):
            draw_row(ax[i], row)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"gradcam_{dataset}_all_{k}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    wrong = {str(r["label"]): int((r["preds"] != r["labels"]).sum()) for r in runs}
    print(f"{len(indices)} images; wrong predictions per model: {wrong}")
    print("saved figures to", out_dir)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--merge", nargs="+", required=True, help=".npz files to merge")
    p.add_argument("--out", default="gradcam_all")
    p.add_argument("--data_dir", default="./data")
    a = p.parse_args()
    merge(a.merge, a.out, a.data_dir)
