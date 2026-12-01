"""Battery SoC estimation and temperature-rise prediction on NASA discharge data.

Usage:
    python scripts/run_experiments.py --csv data/discharge.csv

Evaluation: leave-one-battery-out cross-validation. Each of the four cells is
held out once, and the model is trained on the other three. This tests
generalisation to a cell the model has never seen; a random row split would
leak near-identical neighbouring samples into the test set.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_discharge  # noqa: E402

TASKS = {
    # SoC from signals a BMS measures directly (no elapsed time, which would
    # turn the problem into coulomb counting at constant current).
    "soc": {
        "target": "soc",
        "baseline_features": ["voltage"],
        "features": ["voltage", "current", "temperature", "temp_rise",
                     "dv_dt", "prev_capacity_ah"],
        "scale": 100.0,  # report errors in % SoC
        "unit": "% SoC",
    },
    # Temperature rise from SoC, current and time since discharge start,
    # plus the cell's ageing state.
    "temperature": {
        "target": "temp_rise",
        "baseline_features": ["time_s"],
        "features": ["time_s", "soc", "current", "prev_capacity_ah"],
        "scale": 1.0,
        "unit": "°C",
    },
}


def models():
    return {
        "linear_baseline": LinearRegression(),
        "linear_all_features": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=42),
    }


def evaluate(df, task):
    batteries = sorted(df["battery"].unique())
    per_model = {name: {"rmse": [], "mae": [], "r2": []} for name in models()}

    for held_out in batteries:
        train, test = df[df.battery != held_out], df[df.battery == held_out]
        y_tr, y_te = train[task["target"]], test[task["target"]]
        for name, model in models().items():
            cols = task["baseline_features"] if name == "linear_baseline" else task["features"]
            pred = model.fit(train[cols], y_tr).predict(test[cols])
            s = task["scale"]
            per_model[name]["rmse"].append(np.sqrt(mean_squared_error(y_te, pred)) * s)
            per_model[name]["mae"].append(mean_absolute_error(y_te, pred) * s)
            per_model[name]["r2"].append(r2_score(y_te, pred))

    summary = {}
    for name, m in per_model.items():
        summary[name] = {
            f"rmse_{task['unit']}": round(float(np.mean(m["rmse"])), 3),
            f"mae_{task['unit']}": round(float(np.mean(m["mae"])), 3),
            "r2": round(float(np.mean(m["r2"])), 4),
            "rmse_per_held_out_battery": dict(zip(
                batteries, [round(float(v), 3) for v in m["rmse"]])),
        }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("data/discharge.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = ap.parse_args()

    df = load_discharge(args.csv)
    print(f"{len(df):,} samples, {df.groupby(['battery', 'cycle']).ngroups} "
          f"discharge cycles, cells: {sorted(df.battery.unique())}")

    results = {}
    for name, task in TASKS.items():
        results[name] = evaluate(df, task)
        print(f"\n[{name}] leave-one-battery-out, mean over 4 folds")
        for model, s in results[name].items():
            print(f"   {model:20s} " + ", ".join(
                f"{k}={v}" for k, v in s.items() if k != "rmse_per_held_out_battery"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
