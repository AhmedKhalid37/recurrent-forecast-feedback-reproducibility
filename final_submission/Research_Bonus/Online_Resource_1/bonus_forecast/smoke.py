"""Check forecast mechanics using observed data and one small training batch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import nbeats, data
from .run import DEVICE, initialise


def check_nbeats(checkout, series):
    nbeats.verify_checkout(checkout)
    initialise(42)
    training, validation = data.windows(series, "mg")
    x, y = next(training.batches(4))
    start = training.origins[0]
    np.testing.assert_array_equal(x[0, :, 0], training.scaled[start:start + 100])
    np.testing.assert_array_equal(y[0, :, 0], training.scaled[start + 100:start + 200])
    assert len(training.origins) == 512 and len(validation.origins) == 48
    x, y = x.to(DEVICE), y.to(DEVICE)
    changed = training.values.copy()
    changed[start + 100:start + 200] += 10
    # Copy scaling from the unchanged fit. Only future target values are perturbed.
    changed_context = torch.from_numpy((changed[start:start + 100] - training.mean) / training.std).to(DEVICE)
    torch.testing.assert_close(changed_context, x[0, :, 0], atol=0, rtol=0)
    details = []
    for variant in ("generic", "interpretable"):
        for size in ("smaller", "official"):
            configuration = {"variant": variant, "size": size}
            model = nbeats.Adapter(nbeats.official_model(checkout, configuration)).to(DEVICE)
            model.eval()
            with torch.no_grad():
                direct = model.model(x.squeeze(-1), torch.ones_like(x.squeeze(-1)))
                forecast = model(x)
                assert forecast.shape == (4, 100, 1)
                torch.testing.assert_close(forecast.squeeze(-1), direct, atol=0, rtol=0)
                changed_inputs = x.clone()
                changed_inputs[0, :, 0] = changed_context
                torch.testing.assert_close(model(changed_inputs), forecast, atol=0, rtol=0)
                before = float(F.mse_loss(forecast, y))
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
            for _ in range(100):
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            with torch.no_grad():
                after = float(F.mse_loss(model(x), y))
            if after >= min(before * 0.05, 0.01):
                raise AssertionError(f"{configuration} overfit check: {before:.6g} -> {after:.6g}")
            details.append({**configuration, "overfit_initial_mse": before, "overfit_final_mse": after})
            print(json.dumps(details[-1]), flush=True)
    return {"checks": ["alignment", "forecasts unchanged after future perturbation", "100-step output",
                       "exact official forward equality", "four-window overfit"], "variants": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--series", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(check_nbeats(args.checkout, args.series), indent=2))
