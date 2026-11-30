"""Validation-only grids and separate test evaluation for the published baselines."""
import argparse
from hashlib import file_digest
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter
import traceback

# Required by PyTorch's deterministic CUDA matrix multiplication.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.nn import functional as F

from bai301_run.engine import metrics_from_arrays, save_forecasts
from . import data, nbeats

DEVICE = torch.device("cuda:0")
SEEDS = (42, 123, 2026, 1701, 3255)
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def grid(task):
    if task == "mg":
        keys = ("variant", "size", "lr", "loss")
        axes = (("generic", "interpretable"), ("official", "smaller"), (0.0001, 0.0003, 0.001), ("mse", "mae"))
    else:
        from .electricity import GRID
        keys, axes = zip(*GRID.items())
    return [dict(zip(keys, values)) for values in product(*axes)]


def initialise(seed):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def model_for(task, checkout, settings):
    if task == "mg":
        return nbeats.Adapter(nbeats.official_model(checkout, settings))
    from .electricity import adapter
    return adapter(checkout, settings)


def optimisation(task, model, settings):
    if task == "mg":
        opt = torch.optim.Adam(model.parameters(), lr=settings["lr"])
        return opt, F.mse_loss if settings["loss"] == "mse" else F.l1_loss, 64, 1.0, None
    from .electricity import optimise
    return optimise(model, settings)


@torch.inference_mode()
def score(model, split, destination=None, batch_size=64):
    model.eval()
    predictions, targets = [], []
    for x, y in split.batches(batch_size):
        predictions.append(model(x.to(DEVICE)).squeeze(-1).cpu().numpy())
        targets.append(y.squeeze(-1).numpy())
    forecast, target = np.concatenate(predictions), np.concatenate(targets)
    if forecast.shape != target.shape:
        raise ValueError(f"Forecast shape {forecast.shape} != targets {target.shape}")
    result = metrics_from_arrays(forecast, target, split.std)
    for lead in (1, 20, 50, 100):
        result[f"nrmse_{lead}"] = result[f"rmse_{lead}"] / split.std
    if destination is not None:
        save_forecasts(destination, forecast, target, split)
    return result


def fit(task, checkout, settings, seed, attempt, splits, test_path=None, trial_id=None):
    attempt.mkdir(parents=True, exist_ok=False)
    record = {"task": task, "configuration": settings, "seed": seed, "trial": trial_id, "status": "running"}
    save(attempt / "record.json", record)
    start = perf_counter()
    history = []
    try:
        initialise(seed)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        model = model_for(task, checkout, settings).to(DEVICE)
        record["parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        optimizer, loss_fn, batch_size, clip, schedule = optimisation(task, model, settings)
        train, val = splits
        best, best_epoch = math.inf, 0
        batches = len(train.origins) // batch_size
        if task == "mg":
            decay_steps = max(1, (100 * batches) // 3)
        for epoch in range(1, 101):
            model.train()
            loss_sum = torch.zeros((), device=DEVICE)
            for step, (x, y) in enumerate(train.batches(batch_size, seed=seed + epoch - 1, shuffle=True), 1):
                x, y = x.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(x), y)
                loss.backward()
                if clip is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                loss_sum += loss.detach()
                optimizer.step()
                if task == "mg":
                    iteration = (epoch - 1) * batches + step
                    optimizer.param_groups[0]["lr"] = settings["lr"] * 0.5 ** (iteration // decay_steps)
                elif schedule is not None:
                    schedule(epoch, step)
            training_loss = float(loss_sum) / batches
            if not math.isfinite(training_loss):
                raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
            validation = score(model, val, batch_size=batch_size)["rmse_rollout_norm"]
            history.append({"epoch": epoch, "train_loss": training_loss, "validation_nrmse": validation})
            save(attempt / "history.json", history)
            if validation < best:
                best, best_epoch = validation, epoch
                state = {key: item.detach().cpu().clone() for key, item in model.state_dict().items()}
            if epoch - best_epoch >= 20:
                break
        record.update(best_epoch=best_epoch, validation_nrmse=best, epochs=len(history),
                      train_seconds=perf_counter() - start,
                      peak_gpu_memory_mib=torch.cuda.max_memory_allocated(DEVICE) / 2**20)
        weights = attempt / "weights.pt"
        torch.save(state, weights)
        record["weights_sha256"] = digest(weights)
        if test_path is not None:
            model.load_state_dict(state)
            record["test"] = score(model, data.windows(test_path, task, test=True), attempt / "test.npz", batch_size)
            record["predictions_sha256"] = digest(attempt / "test.npz")
        record["status"] = "ok"
    except Exception:
        record.update(status="failed", error=traceback.format_exc())
    finally:
        record["wall_seconds"] = perf_counter() - start
        save(attempt / "record.json", record)
        if not history:
            save(attempt / "history.json", history)
    print(task, attempt.name, record["status"], f"{record['wall_seconds']:.2f} s", flush=True)
    if record["status"] != "ok":
        print(record["error"], flush=True)
    return record


def tune(args):
    splits = data.windows(args.series, args.task)
    for index, settings in enumerate(grid(args.task), 1):
        trial = args.output / f"trial-{index:02d}"
        if (trial / "attempt-1").exists():
            current = read(trial / "attempt-1" / "record.json")
            if current["configuration"] != settings:
                raise RuntimeError(f"Frozen grid differs at {trial}")
            if index not in args.retry_bug:
                continue
            if current["status"] != "failed":
                raise RuntimeError(f"{trial} has no recorded implementation failure")
        elif args.retry_bug:
            continue
        number = 1 if not args.retry_bug else len(list(trial.glob("attempt-*"))) + 1
        fit(args.task, args.checkout, settings, 42, trial / f"attempt-{number}", splits, trial_id=index)


def select(args):
    ranked = []
    for index, settings in enumerate(grid(args.task), 1):
        attempts = sorted((args.output / f"trial-{index:02d}").glob("attempt-*/record.json"))
        if not attempts:
            raise FileNotFoundError(f"Missing trial {index}")
        records = [read(path) for path in attempts]
        if any(record["status"] == "running" or record["configuration"] != settings for record in records):
            raise RuntimeError(f"Unfinished or inconsistent trial {index}")
        ranked.extend(record for record in records if record["status"] == "ok")
    best = min(ranked, key=lambda row: (row["validation_nrmse"], row["parameters"], row["trial"]))
    path = ROOT / "selections" / f"{args.task}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    save(path, best)
    print(path)


def evaluate(args):
    selections = ["selections/mg.json", "selections/electricity.json"]
    for filename in selections:
        current = (ROOT / filename).read_bytes()
        committed = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{filename}"])
        if current != committed:
            raise RuntimeError(f"Commit the frozen selection before testing: {filename}")
    chosen = read(ROOT / "selections" / f"{args.task}.json")
    splits = data.windows(args.series, args.task)
    for label, seed in [(f"seed-{seed}", seed) for seed in SEEDS] + [("seed-42-repeat", 42)]:
        if (args.output / label).exists():
            raise FileExistsError(args.output / label)
        result = fit(args.task, args.checkout, chosen["configuration"], seed, args.output / label, splits, args.series)
        if result["status"] != "ok":
            raise RuntimeError("A test-stage attempt failed. Preserve all attempts and review the failure.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("tune", "select", "evaluate"))
    parser.add_argument("task", choices=tuple(data.SERIES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkout", type=Path)
    parser.add_argument("--series", type=Path)
    parser.add_argument("--retry-bug", type=int, nargs="+", default=[])
    args = parser.parse_args()
    if args.mode != "select":
        if not args.series or not args.checkout or not torch.cuda.is_available():
            parser.error("Fitting requires CUDA, --series and --checkout.")
        if args.task == "mg":
            nbeats.verify_checkout(args.checkout)
        else:
            from .electricity import verify_checkout
            verify_checkout(args.checkout)
    {"tune": tune, "select": select, "evaluate": evaluate}[args.mode](args)


if __name__ == "__main__":
    main()
