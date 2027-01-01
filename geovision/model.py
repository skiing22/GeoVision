"""The two networks, and the loss."""
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from .radar import IGNORE

MODELS = {
    "unet": (smp.Unet, "mobilenet_v2"),
    "deeplabv3plus": (smp.DeepLabV3Plus, "resnet34"),
}


def build_model(name, pretrained=True):
    """Two input bands (VV, VH), one output (water logit)."""
    architecture, encoder = MODELS[name]
    return architecture(encoder, encoder_weights="imagenet" if pretrained else None, in_channels=2, classes=1)


def flood_loss(logits, mask):
    """BCE + Dice over valid pixels only.

    BCE gives steady gradients for each pixel. Dice looks at overlap, so the
    small water class is not drowned out by land.
    """
    logits = logits[:, 0]
    valid = (mask != IGNORE).float()
    target = (mask == 1).float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    prob = torch.sigmoid(logits) * valid
    dice = (2 * (prob * target).sum() + 1) / (prob.sum() + (target * valid).sum() + 1)
    return bce + 1 - dice
