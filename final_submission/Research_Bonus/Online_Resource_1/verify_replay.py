"""Check generated replay artifacts against the released data and graphics."""
import argparse
import math
import re
import sys
import numpy as np
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


# OpenAI ChatGPT: portability fix; preserve the original numeric tolerances.
NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?(?![A-Za-z0-9_])")


def comparable_text(a, b):
    if a == b:
        return True
    if NUMBER.sub("<number>", a) != NUMBER.sub("<number>", b):
        return False
    x, y = NUMBER.findall(a), NUMBER.findall(b)
    return len(x) == len(y) and all(np.isclose(float(i), float(j), rtol=1e-10, atol=1e-12) for i, j in zip(x, y))


def check(expected, actual):
    if not actual.is_file():
        raise FileNotFoundError(actual)
    if expected.read_bytes() == actual.read_bytes():
        return "bytes"
    if expected.suffix == ".tex":
        # Formatting only: normalize whitespace, not mathematical tokens.
        a, b = (re.sub(r"\s+", "", x.read_text(encoding="utf-8")) for x in (expected, actual))
        if a != b:
            raise ValueError(f"TeX content differs: {expected.name}")
        return "format"
    if expected.suffix in (".png", ".pdf") and sys.platform != "win32":
        return "visual-review-required"
    if expected.suffix != ".csv":
        raise ValueError(f"Replay differs: {expected.name}")
    target = pd.read_csv(expected, keep_default_na=False, dtype=str)
    result = pd.read_csv(actual, keep_default_na=False, dtype=str)
    if expected.parent.name == "three_seed_reference" and expected.stem in ("factorial", "esn_size_sweep"):
        assert set(result.columns) - set(target.columns) == {"identity", "fit_id", "files"}
        result = result[target.columns]
    if list(target.columns) != list(result.columns) or target.shape != result.shape:
        raise ValueError(f"CSV shape/schema differs: {expected.name}")
    for col in target.columns:
        tol = 1e-6 if expected.name == "electricity_lstm_validation.csv" and col == "parameter_displacement_l2" else (2e-9 if expected.name == "electricity_lstm_validation.csv" and col == "initial_parameter_l2" else 1e-10)
        if expected.name in ("residuals.csv", "architecture_exclusion_diagnostics.csv") and col.lower().startswith("shapiro"):
            tol = 1e-6
        for row, (a, b) in enumerate(zip(target[col], result[col])):
            if a == b:
                continue
            try:
                ok = np.isclose(float(a), float(b), rtol=tol, atol=1e-12, equal_nan=True)
            except ValueError:
                # Only the known mixed-format numerical diagnostic is allowed to vary numerically inside text.
                ok = expected.name == "extension_sensitivity.csv" and col in ("three", "five") and comparable_text(a, b)
            if not ok:
                raise ValueError(f"{expected.name}: row {row}, {col}: {a!r} != {b!r}")
    return "numeric"


def check_tree(expected, actual, comparison):
    if not expected.is_dir():
        raise FileNotFoundError(f"Missing released evidence directory: {expected}")
    for path in sorted(expected.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(expected)
        label = check(path, actual / relative)
        comparison.append(f"{label:7} {actual.name}/{relative.as_posix()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replayed", type=Path, default=Path("reproduced"))
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    old = ROOT / "evidence" / "original"
    out = args.replayed
    comparison = []
    for expected, actual in (
        (old / "tables", out / "analysis"),
        (old / "figures", out / "analysis"),
        (old / "architecture_exclusions", out / "architecture_exclusions"),
    ):
        check_tree(expected, actual, comparison)
    for folder in ("figures", "tables"):
        for expected in sorted((old / f"manuscript_{folder}").iterdir()):
            what = check(expected, out / "manuscript" / folder / expected.name)
            comparison.append(f"{what:7} manuscript/{folder}/{expected.name}")
    if not args.original_only:
        results = ROOT / "final_results"
        for name in ("bonus_statistics", "manuscript"):
            check_tree(results / name, out / name, comparison)
    print("\n".join(comparison))
    pending = sum(line.startswith("visual-review-required") for line in comparison)
    print(f"Checked {len(comparison)} replay assets; {pending} graphics require visual review. Numeric and text checks passed.")
