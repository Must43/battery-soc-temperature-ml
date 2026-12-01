"""Plot predicted vs. true SoC and temperature rise for one cycle of the
held-out cell B0018 (model trained on B0005, B0006, B0007)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import load_discharge  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiments import TASKS  # noqa: E402

df = load_discharge(Path("data/discharge.csv"))
train, test = df[df.battery != "B0018"], df[df.battery == "B0018"]
cycle = test[test.cycle == 60]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (name, task) in zip(axes, TASKS.items()):
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                          random_state=42)
    model.fit(train[task["features"]], train[task["target"]])
    pred = model.predict(cycle[task["features"]])
    ax.plot(cycle.time_s / 60, cycle[task["target"]] * task["scale"], label="measured")
    ax.plot(cycle.time_s / 60, pred * task["scale"], "--", label="predicted")
    ax.set_xlabel("time since discharge start [min]")
    ax.set_ylabel("SoC [%]" if name == "soc" else "temperature rise [°C]")
    ax.set_title(f"{name}: unseen cell B0018, cycle 60")
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig("results/example_B0018.png", dpi=120)
print("saved results/example_B0018.png")
