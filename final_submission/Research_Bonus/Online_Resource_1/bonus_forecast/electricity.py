"""Univariate research adapter for the pinned and patched PyPOTS TimeMixer++ backbone."""
import importlib
from pathlib import Path
import subprocess
import sys
import types

import torch
from torch.nn import functional as F

PIN = "dfe19c2cda2f479105b38f499e837cdbd0abe55a"
URL = "https://github.com/WenjieDu/PyPOTS.git"
PATCH = Path(__file__).with_name("pypots-timemixerpp.patch")
GRID = {"lr": (0.001, 0.003, 0.01), "d_model": (16, 32), "layers": (1, 2), "top_k": (1, 3)}


def verify_checkout(path):
    git = ["git", "-C", str(path)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if head != PIN:
        raise RuntimeError("PyPOTS checkout does not match the pinned source")
    diff = subprocess.check_output([*git, "diff", "--full-index", "--unified=2", "HEAD", "--", "pypots"])
    if diff.replace(b"\r\n", b"\n") != PATCH.read_bytes().replace(b"\r\n", b"\n"):
        raise RuntimeError("PyPOTS model must have exactly the disclosed forecasting patch")


def fetch(path):
    if not path.exists():
        subprocess.run(["git", "init", str(path)], check=True)
        prefix = ["git", "-C", str(path)]
        subprocess.run([*prefix, "fetch", "--depth", "1", URL, PIN], check=True)
        subprocess.run([*prefix, "checkout", "--detach", PIN], check=True)
        subprocess.run([*prefix, "apply", str(PATCH)], check=True)
    verify_checkout(path)


def backbone(path, settings, use_norm=False):
    # Import only the required scientific modules. The PyPOTS top-level
    # initializers otherwise import unrelated tasks and pretrained models.
    root = "study_pypots"
    package_path = path.resolve() / "pypots"
    for suffix in ("", ".nn", ".nn.modules", ".nn.modules.transformer"):
        name = root + suffix
        if name not in sys.modules:
            package = types.ModuleType(name)
            package.__path__ = [str(package_path.joinpath(*suffix.strip(".").split(".")))]
            sys.modules[name] = package
    module = importlib.import_module(root + ".nn.modules.timemixerpp.backbone")
    return module.BackboneTimeMixerPP(
        task_name="long_term_forecast", n_steps=100, n_features=1,
        n_pred_steps=100, n_pred_features=1, n_layers=settings["layers"],
        d_model=settings["d_model"], d_ffn=settings["d_model"],
        n_heads=1, dropout=0.0, top_k=settings["top_k"], n_kernels=3,
        channel_mixing=True, channel_independence=True, downsampling_layers=3,
        downsampling_window=2, downsampling_method="conv",
        use_future_temporal_feature=False, use_norm=use_norm,
    )


class Adapter(torch.nn.Module):
    independent_inference = True

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context):
        if self.training:
            return self.model.forecast(context, None)
        # Period selection in the PyPOTS MixerBlock averages over the batch.
        # Evaluate each origin alone so other origins cannot change its period.
        return torch.cat([self.model.forecast(window, None) for window in context.split(1)], dim=0)


def adapter(path, settings):
    return Adapter(backbone(path, settings))


def optimise(model, settings):
    return torch.optim.Adam(model.parameters(), lr=settings["lr"]), F.mse_loss, 64, None, None
