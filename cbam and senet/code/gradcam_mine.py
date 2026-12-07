import torch
from train_cifar10_se import ResNetCifar
from gradcam_eval import run_gradcam

runs = [  # (attention type, label, run folder, layer picker)
    ("baseline", "Baseline", "runs/baseline_sgd_seed0",     lambda m: m.stage3[-1]),
    ("cbam",     "CBAM",     "runs/cbam_adam_seed0_auth",   lambda m: m.att3),
    ("se",       "SE-Net",   "runs/se_adam_seed0_auth",     lambda m: m.att3),
]
for kind, label, path, pick in runs:
    net = ResNetCifar(num_classes=10, attention=kind)
    ck = torch.load(f"{path}/last.pt", map_location="cpu")
    net.load_state_dict(ck["model"] if "model" in ck else ck)
    net.eval()
    run_gradcam(net, layer=pick(net), label=label,
                out_file=f"gradcam_{kind}.npz", data_dir="./data")