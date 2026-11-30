"""Role 3: small U-Net that learns which edges an artist would draw.

The learned method we compare against Canny. evaluate.py calls
predict(image, resolution) for every image:
  * image is ALREADY shrunk to the resolution (512 / 256 / 128 px)
  * we return a line PROBABILITY map (float 0-1) with the SAME height and width
    (no resizing and no threshold here: evaluate.py grows the map back to 512
    and picks the threshold on validation images)

One model is trained per resolution (train_unet.py). predict() loads the
checkpoint for the requested resolution once and keeps it in memory.

Architecture (Ronneberger et al., 2015, made smaller):
  encoder: 4 times [two 3x3 convs + batch norm + ReLU, then 2x2 max pool]
           -> the image shrinks 16x, the network sees more context per pixel
           ("this is hair", "this is a shadow")
  bottleneck: two 3x3 convs at 1/16 size
  decoder: 4 times [2x2 transposed conv (upsample) + skip connection + two convs]
           -> grows back to full size
  skip connections: copy each encoder feature map to the decoder level with
           the same size, so fine detail (thin lines) is not lost in the shrinking
  output: 1x1 conv -> one logit per pixel; sigmoid -> line probability
With base width 32 the channels are 32, 64, 128, 256 and 512 (bottleneck);
about 7.8 million parameters. Trained from scratch, no pretrained weights.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Where the trained checkpoints are. Override with:  export UNET_CKPT_DIR=/some/path
DEFAULT_CKPT_DIR = "/content/drive/MyDrive/ECS174_LineExtractionProject/checkpoints"
REPO_CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints")

# The image is shrunk 2x four times, so its height and width must be a multiple of 16.
# 512, 256 and 128 all are; other sizes (e.g. a demo upload) are padded and cropped back.
DOWNSAMPLE_FACTOR = 16


# ---------------------------------------------------------------------------
# The network
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """3x3 conv -> batch norm -> ReLU, twice. Keeps the height and width."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),   # bias=False: batch norm adds its own shift
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Small U-Net: 3-channel color image in, 1-channel line logits out (same size)."""

    def __init__(self, base=32, depth=4):
        super().__init__()
        widths = [base * 2 ** i for i in range(depth + 1)]       # 32, 64, 128, 256, 512
        self.down = nn.ModuleList()
        in_ch = 3
        for w in widths[:-1]:                                    # encoder blocks
            self.down.append(DoubleConv(in_ch, w))
            in_ch = w
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(widths[-2], widths[-1])
        self.up = nn.ModuleList()
        self.up_conv = nn.ModuleList()
        for w in reversed(widths[:-1]):                          # decoder blocks
            self.up.append(nn.ConvTranspose2d(w * 2, w, 2, stride=2))   # learned 2x upsampling
            self.up_conv.append(DoubleConv(w * 2, w))            # w (upsampled) + w (skip) channels in
        self.head = nn.Conv2d(widths[0], 1, 1)                   # 1x1 conv -> one logit per pixel

    def forward(self, x):
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)              # remember the fine detail at this size
            x = self.pool(x)             # halve height and width
        x = self.bottleneck(x)
        for up, conv, skip in zip(self.up, self.up_conv, reversed(skips)):
            x = up(x)                    # double height and width
            x = torch.cat([skip, x], dim=1)   # skip connection: add back the detail
            x = conv(x)
        return self.head(x)              # logits; sigmoid gives probabilities


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------
# Loss: BCE + Dice
# ---------------------------------------------------------------------------

def soft_dice_loss(logits, target, eps=1.0):
    """1 - Dice, computed on probabilities so it can be trained with gradients.

    Lines are only about 5% of the pixels. BCE alone can get a low loss by
    predicting "no line" almost everywhere; Dice only counts overlap with the
    true lines, so the model is pushed to actually find them.
    """
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    total = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (total + eps)
    return 1 - dice.mean()


def bce_dice_loss(logits, target):
    """The training loss: BCE (every pixel) + Dice (overlap with the lines)."""
    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

def checkpoint_dir():
    return os.environ.get("UNET_CKPT_DIR", DEFAULT_CKPT_DIR)


def checkpoint_path(resolution, kind="best", ckpt_dir=None):
    """unet_<resolution>_best.pt (used for evaluation) or unet_<resolution>_last.pt (resume)."""
    return os.path.join(ckpt_dir or checkpoint_dir(), "unet_%s_%s.pt" % (resolution, kind))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_MODELS = {}   # resolution -> loaded model, so each checkpoint is read only once


def load_model(resolution, ckpt_dir=None, device=None):
    """Load (once) the best checkpoint for this resolution."""
    key = (resolution, ckpt_dir)
    if key in _MODELS:
        return _MODELS[key]
    device = device or get_device()
    candidates = [checkpoint_path(resolution, "best", ckpt_dir)]
    if ckpt_dir is None:
        candidates.append(checkpoint_path(resolution, "best", REPO_CKPT_DIR))
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        raise FileNotFoundError(
            "No U-Net checkpoint for resolution '%s'. Looked for: %s. Train it with "
            "train_unet.py or set UNET_CKPT_DIR to the folder with the .pt files."
            % (resolution, ", ".join(candidates)))
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet(base=ckpt.get("base", 32), depth=ckpt.get("depth", 4))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()            # eval: batch norm uses its saved averages
    _MODELS[key] = model
    return model


# ---------------------------------------------------------------------------
# The method interface used by evaluate.py, demo.py and make_figures.py
# ---------------------------------------------------------------------------

def predict(image, resolution):
    """Color image -> line probability map (H x W float32 in [0, 1]), same size as the input.

    image:      H x W x 3 float 0-1 RGB, ALREADY shrunk by evaluate.py
    resolution: "full", "half" or "quarter" (picks the checkpoint)
    No resizing and no threshold here (evaluate.py does both).
    """
    model = load_model(resolution)
    device = next(model.parameters()).device
    h, w = image.shape[:2]
    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32).transpose(2, 0, 1))[None]
    # pad to a multiple of 16 (only needed for unusual sizes, e.g. demo uploads)
    pad_h, pad_w = (-h) % DOWNSAMPLE_FACTOR, (-w) % DOWNSAMPLE_FACTOR
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    with torch.no_grad():
        prob = torch.sigmoid(model(x.to(device)))[0, 0, :h, :w]
    if device.type == "cuda":
        torch.cuda.synchronize()       # so evaluate.py's timer measures the real GPU time
    return prob.cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    # Self-check without a checkpoint: shapes, parameter count, loss values.
    model = UNet()
    print("parameters: %.2f million" % (count_parameters(model) / 1e6))
    for size in (512, 256, 128):
        out = model(torch.rand(2, 3, size, size))
        assert out.shape == (2, 1, size, size), out.shape
        print("input %d x %d -> output %s  ok" % (size, size, tuple(out.shape)))
    target = (torch.rand(2, 1, 64, 64) < 0.05).float()
    perfect = torch.where(target > 0, 20.0, -20.0)
    print("loss for a perfect prediction: %.4f (should be ~0)" % bce_dice_loss(perfect, target).item())
    print("loss for 'no line anywhere':   %.4f (Dice part ~1)" % bce_dice_loss(torch.full_like(target, -20.0), target).item())
