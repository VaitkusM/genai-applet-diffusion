"""The image models shipped with the applet: what each one is and how it is trained."""

from .models.dit import DiT
from .models.text_encoder import PAD, TextConditioned, TextEncoder
from .models.unet import ImageConditioned, UNet

NUM_CLASSES = 10
TEXT_DIM = 128

# name -> architecture, conditioning, schedule, prediction type
CONFIGS = {
    "unet_label":    dict(arch="unet", cond="label",  schedule="linear", pred_type="v"),
    "unet_label_vp": dict(arch="unet", cond="label",  schedule="cosine", pred_type="eps"),
    "dit_label":     dict(arch="dit",  cond="label",  schedule="linear", pred_type="v"),
    "unet_text":     dict(arch="unet", cond="text",   schedule="linear", pred_type="v"),
    "dit_text":      dict(arch="dit",  cond="text",   schedule="linear", pred_type="v"),
    "unet_sketch":   dict(arch="unet", cond="sketch", schedule="linear", pred_type="v"),
}

# The value that stands for "no condition" (see train.drop_condition).
NULL = {"label": NUM_CLASSES, "text": PAD, "sketch": 0.0}
# The key of the condition in a ColouredMNIST batch.
BATCH_KEY = {"label": "label", "text": "tokens", "sketch": "sketch"}


def build_model(name):
    """Construct the (untrained) model for a config name. All are called as model(x, t, cond)."""
    cfg = CONFIGS[name]
    arch, cond = cfg["arch"], cfg["cond"]
    if cond == "label":
        return UNet(num_classes=NUM_CLASSES) if arch == "unet" else DiT(num_classes=NUM_CLASSES)
    if cond == "text":
        network = UNet(context_dim=TEXT_DIM) if arch == "unet" else DiT(text="joint", context_dim=TEXT_DIM)
        return TextConditioned(TextEncoder(TEXT_DIM), network)
    if cond == "sketch":
        return ImageConditioned(UNet(in_channels=3 + 1))
    raise ValueError(name)
