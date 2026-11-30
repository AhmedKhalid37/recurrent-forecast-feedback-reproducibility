"""Adapter around the ServiceNow/Element AI reference N-BEATS implementation."""
import subprocess
import sys
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

PIN = "c746a4f13ffc957487e0c3279b182c3030836053"
URL = "https://github.com/ServiceNow/N-BEATS.git"


def fetch(path):
    if not path.exists():
        subprocess.run(["git", "init", str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1", URL, PIN], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", PIN], check=True)
    verify_checkout(path)


def verify_checkout(path):
    git = ["git", "-C", str(path)]
    head = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output([*git, "diff", "HEAD", "--", "models", "experiments"], text=True).strip()
    if head != PIN or dirty:
        raise RuntimeError("N-BEATS checkout does not match the pinned official source")


@contextmanager
def upstream(path):
    sys.path.insert(0, str(path.resolve()))
    try:
        from experiments import model
        # NumPy removed its alias for the built-in float. The compatibility shim
        # is active only during construction of the upstream polynomial basis.
        with patch.object(np, "float", float, create=True):
            yield model
    finally:
        sys.path.pop(0)


def official_model(path, settings):
    with upstream(path) as model:
        if settings["variant"] == "generic":
            stacks = 30 if settings["size"] == "official" else 15
            return model.generic(100, 100, stacks=stacks, layers=4, layer_size=512)
        trend, season = (256, 2048) if settings["size"] == "official" else (128, 1024)
        return model.interpretable(
            100, 100, trend_blocks=3, trend_layers=4, trend_layer_size=trend,
            degree_of_polynomial=2, seasonality_blocks=3, seasonality_layers=4,
            seasonality_layer_size=season, num_of_harmonics=1,
        )


class Adapter(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context):
        observed = context.squeeze(-1)
        return self.model(observed, torch.ones_like(observed)).unsqueeze(-1)
