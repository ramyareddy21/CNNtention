import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]


class BasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.stride = stride
        self.extra = out_ch - in_ch

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        shortcut = x
        if self.stride != 1:
            shortcut = x[:, :, ::2, ::2]
            shortcut = F.pad(shortcut, (0, 0, 0, 0, self.extra // 2, self.extra // 2))
        return F.relu(out + shortcut)


class MHA(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        self.heads = heads
        self.d = channels // heads
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.out = nn.Conv2d(channels, channels, 1)
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        N, C, H, W = x.shape
        q = self.q(x).view(N, self.heads, self.d, H * W).transpose(2, 3)
        k = self.k(x).view(N, self.heads, self.d, H * W).transpose(2, 3)
        v = self.v(x).view(N, self.heads, self.d, H * W).transpose(2, 3)
        pad = (-self.d) % 4
        q, k, v = [F.pad(t, (0, pad)).contiguous() for t in (q, k, v)]
        out = F.scaled_dot_product_attention(q, k, v, scale=1 / math.sqrt(self.d))
        out = out[..., :self.d]
        out = out.transpose(2, 3).reshape(N, C, H, W)
        out = self.out(out)
        return self.w * out + x


class ResNet20(nn.Module):
    def __init__(self, use_mha=True, num_classes=10):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        self.stage1 = nn.Sequential(BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16))
        self.stage2 = nn.Sequential(BasicBlock(16, 32, 2), BasicBlock(32, 32), BasicBlock(32, 32))
        self.stage3 = nn.Sequential(BasicBlock(32, 64, 2), BasicBlock(64, 64), BasicBlock(64, 64))
        self.att1 = MHA(16) if use_mha else nn.Identity()
        self.att2 = MHA(32) if use_mha else nn.Identity()
        self.att3 = MHA(64) if use_mha else nn.Identity()
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))
        x = self.att1(self.stage1(x))
        x = self.att2(self.stage2(x))
        x = self.att3(self.stage3(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3)

    def forward(self, x):
        batch, channels, _, _ = x.shape
        channel = torch.sigmoid(self.mlp(x.mean((2, 3))) + self.mlp(x.amax((2, 3))))
        x = x * channel.view(batch, channels, 1, 1)
        spatial = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        return x * torch.sigmoid(self.spatial(spatial))


class SqueezeExcitation(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
        )

    def forward(self, x):
        batch, channels, _, _ = x.shape
        gate = torch.sigmoid(self.fc(x.mean((2, 3))))
        return x * gate.view(batch, channels, 1, 1)


class AttentionResidual(nn.Module):
    def __init__(self, attention, weighted=False):
        super().__init__()
        self.attn = attention
        self.w = nn.Parameter(torch.zeros(1)) if weighted else None

    def forward(self, x):
        output = self.attn(x)
        if self.w is not None:
            output = self.w * output
        return output + x


def _make_comparison_attention(kind, channels):
    if kind == "baseline":
        return nn.Identity()
    if kind == "cbam":
        return AttentionResidual(CBAM(channels, reduction=16))
    if kind == "se":
        return AttentionResidual(SqueezeExcitation(channels, reduction=16))
    raise ValueError(f"Unknown comparison model: {kind}")


class ComparisonResNet20(nn.Module):
    def __init__(self, attention="baseline"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.stage1 = nn.Sequential(BasicBlock(16, 16), BasicBlock(16, 16), BasicBlock(16, 16))
        self.stage2 = nn.Sequential(BasicBlock(16, 32, 2), BasicBlock(32, 32), BasicBlock(32, 32))
        self.stage3 = nn.Sequential(BasicBlock(32, 64, 2), BasicBlock(64, 64), BasicBlock(64, 64))
        self.fc = nn.Linear(64, 10)
        self.att1 = _make_comparison_attention(attention, 16)
        self.att2 = _make_comparison_attention(attention, 32)
        self.att3 = _make_comparison_attention(attention, 64)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.att1(self.stage1(x))
        x = self.att2(self.stage2(x))
        x = self.att3(self.stage3(x))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def load_model(path):
    model = ResNet20(use_mha=True)
    state_dict = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_comparison_model(attention, path):
    model = ComparisonResNet20(attention=attention)
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess(pil_image):
    image = pil_image.convert("RGB")
    width, height = image.size
    side = min(width, height)
    left = (width - side) // 2
    top = (height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    image = image.resize((32, 32), Image.Resampling.BICUBIC)

    tensor = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))
    tensor = tensor.permute(2, 0, 1).div_(255.0)
    mean = torch.tensor(MEAN, dtype=tensor.dtype).view(3, 1, 1)
    std = torch.tensor(STD, dtype=tensor.dtype).view(3, 1, 1)
    return ((tensor - mean) / std).unsqueeze(0), image


def predict_probabilities(model, x):
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0].cpu().numpy()


def predict(model, x):
    probabilities = predict_probabilities(model, x)
    values, indices = torch.topk(torch.from_numpy(probabilities), k=5)
    return [(CLASSES[index], value.item()) for value, index in zip(values, indices)]


def gradcam(model, x, target_class):
    activations = {}
    gradients = {}

    def capture_activation(_module, _inputs, output):
        activations["value"] = output
        output.register_hook(lambda gradient: gradients.setdefault("value", gradient))

    handle = model.att3.register_forward_hook(capture_activation)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(x)
            logits[0, target_class].backward()

        activation = activations["value"].detach()
        gradient = gradients["value"].detach()
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        heatmap = F.relu((weights * activation).sum(dim=1, keepdim=True))
        heatmap = F.interpolate(heatmap, size=(32, 32), mode="bilinear", align_corners=False)
        heatmap = heatmap[0, 0]
        maximum = heatmap.max()
        if maximum > 0:
            heatmap = heatmap / maximum
        return heatmap.cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
