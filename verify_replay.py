"""Check generated replay artifacts against the released data and graphics."""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def check(expected, actual):
    if expected.read_bytes() == actual.read_bytes():
        return "bytes"
    if expected.suffix != ".csv":
        raise ValueError(f"Replay differs: {expected.name}")
    target = pd.read_csv(expected)
    result = pd.read_csv(actual)
    if expected.parent.name == "three_seed_reference" and expected.stem in ("factorial", "esn_size_sweep"):
        assert set(result.columns) - set(target.columns) == {"identity", "fit_id", "files"}
        result = result[target.columns]
    pd.testing.assert_frame_equal(target, result, check_dtype=False, rtol=1e-10, atol=1e-12)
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
    print(f"Verified {len(comparison)} replay assets.")
