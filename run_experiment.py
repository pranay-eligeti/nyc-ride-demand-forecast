"""Train and evaluate on the committed hourly counts (no network needed).

    python run_experiment.py
"""
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from demand import data as D
from demand import evaluate as E
from demand import plots

ROOT = Path(__file__).resolve().parent
DERIVED = ROOT / "data" / "derived"
RESULTS = ROOT / "results"
SPLITS = {"train": ("2025-11-01", "2026-06-30"), "validation": ("2026-07-01", "2026-08-31"),
          "test": ("2026-09-01", "2026-10-31")}


def main():
    started = time.time()
    RESULTS.mkdir(exist_ok=True)
    frame, zones, provenance = D.load_derived(DERIVED)
    with threadpool_limits(int(os.environ.get("N_THREADS", "4"))):
        runs = {h: E.run_horizon(frame, zones, SPLITS, h) for h in (1, 24)}

    rows = runs[1]["rows"]
    result = dict(
        data=dict(months=provenance["months"], zones=len(zones),
                  derived_sha256=provenance["derived_files"]["hourly_pickups.csv.gz"]["sha256"],
                  pickups=int(frame.to_numpy().sum()),
                  zero_zone_hours=float((frame.to_numpy() == 0).mean())),
        splits={k: dict(first=str(frame.index[v[0]]), last=str(frame.index[v[-1]]),
                        hours=len(v)) for k, v in rows.items()},
        wape_definition="sum(|actual - predicted|) / sum(actual) over all zone-hours",
        horizons={})
    for horizon, run in runs.items():
        table = run["table"]
        best = {kind: min((n for n in table if table[n]["kind"] == kind),
                          key=lambda n: table[n]["validation"]["mae"])
                for kind in ("model", "baseline")}
        result["horizons"][f"{horizon}h"] = dict(
            methods=table, best_model=best["model"], best_baseline=best["baseline"],
            chosen_on="validation MAE",
            test_mae_model_minus_baseline=E.bootstrap_daily_mae(
                run["actual"], run["predictions"][best["model"]],
                run["predictions"][best["baseline"]]))

    # Saved test predictions drive the dashboard without retraining.
    test_hours = frame.index[rows["test"]]
    one, day = runs[1], runs[24]
    pred = pd.DataFrame({
        "hour": np.repeat(test_hours.strftime("%Y-%m-%d %H:%M:%S"), frame.shape[1]),
        "zone": np.tile(frame.columns, len(test_hours)),
        "actual": one["actual"].ravel().astype(int),
    })
    best_1h = result["horizons"]["1h"]["best_model"]
    best_24h = result["horizons"]["24h"]["best_model"]
    for name, matrix in (("model_1h", one["predictions"][best_1h]),
                         ("model_24h", day["predictions"][best_24h]),
                         ("last_value", one["predictions"]["last_value"]),
                         ("same_hour_last_week", one["predictions"]["same_hour_last_week"])):
        pred[name] = np.round(matrix.ravel(), 1)
    D.write_csv_gz(pred, RESULTS / "test_predictions.csv.gz")

    actual = pd.DataFrame(one["actual"], index=test_hours, columns=frame.columns)
    model = pd.DataFrame(one["predictions"][best_1h], index=test_hours, columns=frame.columns)
    totals = actual.sum()
    per_zone = pd.DataFrame({
        "zone_id": frame.columns, "zone": [zones[i]["name"] for i in frame.columns],
        "test_pickups": totals.to_numpy().astype(int),
        "mean_per_hour": actual.mean().round(2).to_numpy(),
        "model_1h_mae": (actual - model).abs().mean().round(3).to_numpy(),
        "model_1h_wape": ((actual - model).abs().sum() / totals.replace(0, np.nan)).round(4).to_numpy(),
    }).sort_values("test_pickups", ascending=False)
    per_zone.to_csv(RESULTS / "zone_errors.csv", index=False, lineterminator="\n")
    busiest = [int(i) for i in per_zone["zone_id"].head(3)]
    result["busiest_zones_1h"] = per_zone.head(10).to_dict("records")

    week = slice("2026-10-05", "2026-10-18")
    panels = [("Manhattan total", actual.loc[week].index,
               {"actual": actual.loc[week].sum(axis=1), "model_1h": model.loc[week].sum(axis=1),
                "same_hour_last_week": pd.DataFrame(
                    one["predictions"]["same_hour_last_week"], index=test_hours).loc[week].sum(axis=1)})]
    last_week = pd.DataFrame(one["predictions"]["same_hour_last_week"], index=test_hours,
                             columns=frame.columns)
    for zone in busiest:
        panels.append((zones[zone]["name"], actual.loc[week].index,
                       {"actual": actual.loc[week, zone], "model_1h": model.loc[week, zone],
                        "same_hour_last_week": last_week.loc[week, zone]}))
    plots.series_figure(panels, "Actual vs one-hour-ahead forecast, test weeks of 5-18 October 2026"
                        ).savefig(RESULTS / "actual_vs_predicted.png", dpi=110)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 7), constrained_layout=True)
    indexed = per_zone.set_index("zone_id")
    plots.draw_zone_map(axes[0], zones, indexed["mean_per_hour"].to_dict(), "pickups / hour")
    axes[0].set_title("Mean observed demand (test)")
    plots.draw_zone_map(axes[1], zones, indexed["model_1h_wape"].fillna(1).clip(upper=1).to_dict(),
                        "WAPE (capped at 1)", cmap="Blues", vmax=1)
    axes[1].set_title("1 h model error (test)")
    fig.savefig(RESULTS / "zone_map.png", dpi=110)

    result["environment"] = dict(python=platform.python_version(), numpy=np.__version__,
                                 pandas=pd.__version__, sklearn=sklearn.__version__,
                                 runtime_seconds=round(time.time() - started, 1),
                                 note="Runtime measured while the machine was running other work.")
    (RESULTS / "metrics.json").write_text(json.dumps(result, indent=1) + "\n",
                                          encoding="utf-8", newline="\n")
    for horizon, block in result["horizons"].items():
        print(f"\nHorizon {horizon}: {'method':<26}{'val MAE':>9}{'MAE':>8}{'RMSE':>8}{'WAPE':>8}")
        for name, info in block["methods"].items():
            t = info["test"]
            print(f"{'':12}{name:<26}{info['validation']['mae']:>9.3f}{t['mae']:>8.3f}"
                  f"{t['rmse']:>8.3f}{t['wape']:>8.2%}")
        print(json.dumps(block["test_mae_model_minus_baseline"]))
    print(f"total {result['environment']['runtime_seconds']} s")


if __name__ == "__main__":
    main()
