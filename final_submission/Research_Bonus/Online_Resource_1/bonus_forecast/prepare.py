"""Fetch pinned forecast implementations and regenerate the study arrays."""
import argparse
from hashlib import file_digest
from pathlib import Path

import numpy as np

from bai301_run.engine import (aggregate_electricity, download_electricity_zip,
                               extract_tsf_text, generate_mackey_glass, parse_tsf_records)

from . import data, electricity, nbeats


def model_code(destination):
    destination.mkdir(parents=True, exist_ok=True)
    nbeats.fetch(destination / "nbeats")
    electricity.fetch(destination / "pypots")


def verify_series(path, name):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != data.SERIES[name]["file_sha"]:
            raise ValueError(f"Generated {name} array differs from the study")


def make_data(destination):
    destination.mkdir(parents=True, exist_ok=True)
    mg = destination / "mg.npy"
    if not mg.exists():
        np.save(mg, generate_mackey_glass())
    verify_series(mg, "mg")
    archive = destination / "electricity_hourly_dataset.zip"
    if not archive.exists():
        download_electricity_zip(archive)
    with archive.open("rb") as stream:
        if file_digest(stream, "md5").hexdigest() != "18096614662b02640d265ad2a6a416bd":
            raise ValueError("Monash source archive MD5 mismatch")
    power = destination / "electricity.npy"
    if not power.exists():
        values, _ = aggregate_electricity(parse_tsf_records(extract_tsf_text(archive)))
        np.save(power, values)
    verify_series(power, "electricity")
    print("Both study arrays match their published SHA-256 digests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(".upstream"))
    parser.add_argument("--data", type=Path, default=Path("local_runs/data"))
    args = parser.parse_args()
    model_code(args.upstream)
    make_data(args.data)
