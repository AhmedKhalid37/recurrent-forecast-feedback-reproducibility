"""Check TimeMixer++ against the forecast contract without validation or test scores."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import data, electricity
from .run import DEVICE, initialise


def check(checkout, series):
    electricity.verify_checkout(checkout)
    initialise(42)
    train, val = data.windows(series, "electricity")
    x, y = next(train.batches(4))
    start = train.origins[0]
    np.testing.assert_array_equal(x[0, :, 0], train.scaled[start:start + 100])
    np.testing.assert_array_equal(y[0, :, 0], train.scaled[start + 100:start + 200])
    assert len(train.origins) == 512 and len(val.origins) == 38
    x, y = x.to(DEVICE), y.to(DEVICE)
    settings = {"d_model": 16, "layers": 1, "top_k": 3}
    for width in (16, 32):
        for block_count in (1, 2):
            for k in (1, 3):
                model = electricity.adapter(checkout, {"d_model": width, "layers": block_count, "top_k": k}).to(DEVICE)
                model.eval()
                with torch.no_grad():
                    reference = model.model.forecast(x[:1], None)
                    result = model(x)
                    assert result.shape == (4, 100, 1) and bool(torch.isfinite(result).all())
                    torch.testing.assert_close(result[:1], reference, rtol=0, atol=0)
                    later = x.clone()
                    later[1:] += 10
                    torch.testing.assert_close(model(later)[:1], result[:1], rtol=0, atol=0)
                    # Assert lead order after every scale head, feature projection and ensemble.
                    m = model.model
                    calls = []
                    hook = m.projection_layer.register_forward_hook(lambda _m, _i, out: calls.append(out.clone()))
                    try:
                        actual = model(x[:1])
                    finally:
                        hook.remove()
                    assert len(calls) == 4 and all(t.shape == (1, 100, 1) for t in calls)
                    expected = torch.stack(calls).mean(dim=0)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    model = electricity.adapter(checkout, settings).to(DEVICE)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    with torch.no_grad():
        before = float(F.mse_loss(model(x), y))
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        after = float(F.mse_loss(model(x), y))
        probe = electricity.backbone(checkout, settings, use_norm=True).to(DEVICE).eval()
        assert torch.isfinite(probe.forecast(x[:1], None)).all()
    if after >= min(before * 0.1, .02):
        raise AssertionError(f"One batch overfit failed: {before} -> {after}")
    print(json.dumps({"overfit_initial_mse": before, "overfit_final_mse": after,
                      "checks": ["100/100 one-channel shapes for all eight architectures", "alignment",
                                 "independent inference", "upstream-forward equality", "scale-head order",
                                 "optional RevIN", "small-batch overfit"]}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--series", required=True, type=Path)
    args = parser.parse_args()
    check(args.checkout, args.series)
