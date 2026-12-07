# Baseline ResNet-20, CBAM and SE-Net (Tisha)

Part of our CS747 project (George Mason University): **Reproducing and Extending CNNtention: Do Attention Modules Really Help CNNs?**

This folder holds my part of the work: the plain **ResNet-20 baseline (SGD)**, **CBAM**, and **SE-Net** (the extra module we added). Self-attention and MHA are in the other folders of this repository.

## Main result (CIFAR-10, final-epoch accuracy, mean of seeds 0, 42, 100)

| Model | Mean ± std (%) | Parameters |
| --- | --- | --- |
| Baseline (SGD) | 91.55 ± 0.23 | 269,722 |
| CBAM | 90.80 ± 0.32 | 270,810 |
| SE-Net | 90.84 ± 0.35 | 270,513 |

For the full results (all five models, CIFAR-100, cost and robustness), see the final report.

## What is in this folder

```
code/      training, robustness and plotting scripts, and the Slurm job files
models/    final-epoch weights (.pt), one per run
results/   results.json of each run, and the robustness tables (seed 0)
figures/   accuracy bars, training curves, robustness plot
report/    final report (PDF)
```

### Models (`models/`)
One file per run, named `<model>_<optimizer>_seed<seed>[_auth].pt`:
`baseline_sgd_seed{0,42,100}`, `cbam_adam_seed{0,42,100}_auth`, `se_adam_seed{0,42,100}_auth`.
These are the **final-epoch** weights (epoch 182), not the best epoch.

## Training settings

| Model | Optimizer | Learning rate | Weight decay | LR drops (epoch) |
| --- | --- | --- | --- | --- |
| Baseline | SGD, momentum 0.9 | 0.1 | 1e-4 | 91, 136 |
| CBAM | Adam | 0.005 | 1e-4 | 45, 91, 136 |
| SE-Net | Adam | 0.005 | 1e-4 | 45, 91, 136 |

All runs: 182 epochs, batch size 128, all 50,000 training images, random flip and random crop (4-pixel padding), CIFAR mean/std normalisation, **no early stopping**. Seeds 0, 42 and 100 on CIFAR-10. CIFAR-100 uses seed 42.
CBAM and SE-Net use reduction ratio 16, one module after each of the three ResNet stages, and a plain residual connection.

## How to load a model

```python
import torch
from train_cifar10_se import ResNetCifar   # in code/

net = ResNetCifar(num_classes=10, attention="cbam")   # "baseline", "cbam" or "se"
ck = torch.load("models/cbam_adam_seed0_auth.pt", map_location="cpu")
net.load_state_dict(ck["model"] if "model" in ck else ck)
net.eval()
```

Input images must be normalised with the CIFAR-10 mean and std
(`mean = (0.4914, 0.4822, 0.4465)`, `std = (0.2470, 0.2435, 0.2616)`) before going into the model.
The attention type has to match the checkpoint (a CBAM file will not load as `"se"`).
For CIFAR-100 use `num_classes=100`.

## How to re-train (on the Hopper cluster)

```bash
# one run: model, seed, dataset, optimizer, learning rate, weight decay, LR drops
sbatch --export=ALL,MODEL=cbam,SEED=0,DATASET=cifar10,OPT=adam,LR=0.005,WD=0.0001,MILESTONES=45_91_136,EPOCHS=182 code/run_train_se.slurm
```

Notes:
- The list of learning-rate drops is written with underscores (`45_91_136`) because `sbatch --export` splits on commas.
- Datasets are downloaded by torchvision on the first run.
- `run_train_se.slurm` loads the Python environment itself (edit the `module load` and `source` lines for your own cluster).

## Robustness (seed 0)

`code/robustness.py` loads the final-epoch models and measures accuracy under Gaussian noise (std 0.05, 0.10, 0.20), FGSM and 10-step PGD at 2/255, 4/255 and 8/255 (white-box attacks, pixels on a 0-1 scale). Results are in `results/robustness_runs.csv` and `results/robustness_table.md`.
`code/robust_eval.py` does the same for any PyTorch model (our teammates used it for their models).

## Plots

`code/plot_curves.py` draws the test-error curves (`figures/curves_all.png`) from each run's `results.json` and the teammates' per-epoch CSV files.

## External code and data

- CIFAR-10 / CIFAR-100: https://www.cs.toronto.edu/~kriz/cifar.html (loaded with torchvision)
- PyTorch: https://pytorch.org
- Original paper: https://arxiv.org/abs/2412.11657 and its code https://github.com/AttentionSeekers/CNNtention
- No pre-trained weights are used.

## Team

Tisha Rakesh Shah (baseline, CBAM, SE-Net, robustness code), Ramya Ramana Reddy (MHA), Jayalakshmi Chittajallu (self-attention).
