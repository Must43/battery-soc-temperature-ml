# Li-ion Battery ML: State-of-Charge Estimation and Temperature-Rise Prediction

Two data-driven BMS tasks on the public **NASA PCoE Li-ion battery dataset**: four 18650 cells (B0005, B0006, B0007, B0018), 636 constant-current discharge cycles (2 A ≈ 1C, 24 °C ambient), about 170,000 measurements.

1. **SoC estimation** from voltage, current and temperature
2. **Temperature-rise prediction** from SoC, current and time since discharge start

![Prediction on an unseen cell](results/example_B0018.png)

## Method

**Labels** (`src/data.py`)
- **SoC:** coulomb counting within each discharge cycle (integrated current), normalised to the charge delivered in that cycle, so 100 % at the start and 0 % at the voltage cut-off.
- **Temperature rise:** cell temperature minus the temperature at the start of the cycle.

**Features.** For SoC I deliberately left out elapsed time. At constant current, time alone gives SoC exactly, and the model would just learn coulomb counting. The SoC model only gets what a BMS measures at that moment: voltage, current, temperature, temperature rise, dV/dt and the capacity measured in the previous cycle (ageing state).

**Evaluation: leave-one-battery-out.** Each cell is held out once and the model is trained on the other three. A random row split would put near-identical neighbouring samples in train and test and inflate the scores.

**Models:** linear regression on a single signal (baseline), linear regression on all features, Random Forest, Histogram Gradient Boosting.

## Results (mean over 4 held-out cells)

**SoC estimation**

| Model | RMSE [% SoC] | MAE [% SoC] | R² |
|---|---|---|---|
| Linear, voltage only (baseline) | 12.9 | 9.7 | 0.800 |
| Linear, all features | 7.6 | 6.5 | 0.927 |
| **Random Forest** | **3.4** | **2.4** | **0.984** |
| Gradient Boosting | 3.6 | 2.7 | 0.981 |

Random Forest cuts the RMSE by **74 %** against the voltage-only baseline and by **56 %** against linear regression on the same features.

**Temperature-rise prediction**

| Model | RMSE [°C] | MAE [°C] | R² |
|---|---|---|---|
| Linear, time only (baseline) | 1.43 | 1.13 | 0.846 |
| Linear, all features | 1.09 | 0.96 | 0.885 |
| **Random Forest** | **0.66** | **0.53** | **0.964** |
| Gradient Boosting | 0.67 | 0.54 | 0.964 |

Per-cell results are in [`results/metrics.json`](results/metrics.json).

## What I learned

- **Cell-to-cell variation is the main error source.** SoC RMSE is 1.7 % on B0005 but 5.0 % on B0018. B0018 has fewer cycles and ages differently, so a model trained on three cells doesn't fully transfer. The plot shows the typical error: SoC in the middle of the discharge, where the voltage curve is flat.
- **Voltage alone is a weak SoC signal for Li-ion** because of that flat plateau. Temperature rise and the ageing state (previous-cycle capacity) add the most.
- **Temperature rise is non-linear in time.** The fast initial rise, the plateau and the steep rise near end of discharge are why tree models beat linear regression.

## Limitations

- Only constant-current 1C discharges at one ambient temperature. Real drive cycles with dynamic current would be much harder. The next step is the LG 18650HG2 drive-cycle dataset (−20 to 40 °C).
- The SoC label is normalised per cycle, so it measures SoC relative to the capacity delivered in that cycle. That is not the same as an absolute SoC against nominal capacity.
- Four cells is a small population for claims about generalisation.

## Run it

```bash
pip install -r requirements.txt
# NASA PCoE Battery Data Set: https://www.nasa.gov/intelligent-systems-division/ (Prognostics Data Repository)
# A flattened CSV of the discharge cycles (discharge.csv) is available at
#   https://github.com/fmardero/battery_aging
# Put it at data/discharge.csv
python scripts/run_experiments.py     # metrics, ~7 min on a laptop
python scripts/plot_example.py        # results/example_B0018.png
```

## Dataset
B. Saha and K. Goebel (2007). *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center.
