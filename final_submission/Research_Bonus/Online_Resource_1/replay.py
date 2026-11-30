"""Regenerate manuscript and supplemental figures and tables from saved evidence."""
import argparse
from pathlib import Path
import sys

import pandas as pd

from forecasting.analyze import analyze
from forecasting.extension_sensitivity import rebuild

ROOT = Path(__file__).resolve().parent


def legacy_diagnostics(root, out, main):
    import json

    import numpy as np
    import torch

    from bai301_run import engine as e

    records = {p.name: p for p in (root / "fits").glob("factorial-*/*") if p.is_dir()}

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    weak=main[(main.dataset=="electricity")&(main.architecture=="LSTM")]
    clips=main[main.architecture.isin(("RNN","LSTM","GRU"))]
    clips.groupby(["dataset","architecture","clip"])[["clipping_fraction","gradient_norm_mean","gradient_norm_p95"]].agg(["mean","median","min","max"]).to_csv(out/"clipping.csv")
    rows=[]
    for _,r in weak.iterrows():
        folder=records[r.fit_id]
        with np.load(folder/"validation.npz",allow_pickle=False) as z:
            std_pred=float(np.std(z["predictions"],dtype="d"))
            pred_target_std=float(np.std(z["targets"],dtype="d"))
        history=read(folder/"history.json")
        e.seed_all(int(r.seed))
        width=e.match_hidden_sizes(64)["LSTM"]
        initial=e.ForecastNet("LSTM",width).state_dict()
        selected_weights=torch.load(folder/"weights.pt",weights_only=True,map_location="cpu")
        initial_norm=float(torch.sqrt(sum(t.double().square().sum() for t in initial.values())).item())
        update=float(torch.sqrt(sum((selected_weights[k].double()-t.double()).square().sum()
                                    for k,t in initial.items())).item())
        rows.append(dict(fit_id=r.fit_id,seed=r.seed,validation_nrmse=r.val_rmse_rollout_norm,
                         validation_prediction_sd=std_pred,validation_target_sd=pred_target_std,
                         selected_epoch=r.best_epoch,parameter_displacement_l2=update,
                         initial_parameter_l2=initial_norm,
                         mean_preclip_norm=r.gradient_norm_mean,updates=r.optimizer_updates,
                         first_epoch_loss=history[0]["mean_train_loss"],final_epoch_loss=history[-1]["mean_train_loss"]))
    pd.DataFrame(rows).to_csv(out/"electricity_lstm_validation.csv",index=False)


def original(root, output):
    study = root / "evidence" / "original"
    analysis, project, diagnostics = (output / name for name in ("analysis", "manuscript", "architecture_exclusions"))
    analyze(study / "run", analysis, factorial_seeds=5)
    rebuild(analysis)
    legacy_diagnostics(study / "run", analysis, pd.read_csv(analysis / "factorial.csv"))
    followup = pd.read_csv(analysis / "followup.csv")
    columns = [f"{split}_rmse_{lead}" for split in ("val","test") for lead in (1,20,50,100)]
    followup.groupby(["dataset","architecture"])[columns].agg(["mean","std"]).to_csv(analysis / "source_units_at_leads.csv")
    sys.path.insert(0, str(root / "study_assets"))
    try:
        from build_assets import build
        build(study / "manuscript_data", project, diagnostics)
    finally:
        sys.path.pop(0)
    return analysis, project, diagnostics


def replay(root, output, original_only):
    analysis, project, diagnostics = original(root, output)
    if original_only:
        print(f"Replayed original figures and tables in {output}.")
        return
    from bonus_forecast.statistics import build
    from bonus_forecast.assets import build as render
    from bonus_forecast.verify_predictions import verify, verify_intervals

    original_run = root / "evidence" / "original" / "run"
    final = root / "evidence" / "final"
    comparisons = output / "bonus_statistics"
    build(final, analysis, diagnostics, original_run / "data" / "data_audit.json", comparisons)
    verify(final, original_run, comparisons / "new_final_fits.csv")
    verify_intervals(comparisons / "new_final_fits.csv", analysis, comparisons / "new_comparisons.csv")
    render(comparisons, root / "selections", project)
    # OpenAI ChatGPT: regenerate the separate exploratory table from saved predictions.
    from exploratory.verify_exploratory import build as build_exploratory
    build_exploratory(project / "tables" / "exploratory.tex")
    print(f"Replayed original, published-baseline and exploratory tables and figures in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"))
    parser.add_argument("--original-only", action="store_true")
    args = parser.parse_args()
    replay(ROOT, args.output, args.original_only)
