"""Load NASA Li-ion discharge cycles and add a coulomb-counted SoC label.

NASA PCoE battery dataset (B0005, B0006, B0007, B0018): 18650 cells cycled
at 24 °C ambient and discharged at a constant 2 A (~1C) until a voltage
cut-off. Each row is one measurement within one discharge cycle.
"""
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {
    "Voltage_measured": "voltage",
    "Current_measured": "current",
    "Temperature_measured": "temperature",
    "Time": "time_s",
    "Capacity": "capacity_ah",
    "id_cycle": "cycle",
    "Battery": "battery",
}


def load_discharge(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=list(COLUMNS)).rename(columns=COLUMNS)
    df = df.sort_values(["battery", "cycle", "time_s"]).reset_index(drop=True)
    g = df.groupby(["battery", "cycle"])

    # Coulomb counting: charge removed since the start of the cycle (Ah).
    # Current is negative during discharge, so take the absolute value.
    dt_h = g["time_s"].diff().fillna(0.0) / 3600.0
    df["ah_out"] = (df["current"].abs() * dt_h).groupby(
        [df["battery"], df["cycle"]]).cumsum()

    # SoC = 1 at the start of a discharge, 0 at the cut-off. Normalising by the
    # charge actually delivered in the cycle keeps the label in [0, 1].
    total = df.groupby(["battery", "cycle"])["ah_out"].transform("max")
    df["soc"] = 1.0 - df["ah_out"] / total

    # Temperature rise relative to the start of the cycle
    df["temp_rise"] = df["temperature"] - g["temperature"].transform("first")

    # Ageing indicator a BMS would know: capacity measured in the previous cycle
    cap = df.groupby(["battery", "cycle"])["capacity_ah"].first()
    prev_cap = cap.groupby(level=0).shift(1).fillna(cap.groupby(level=0).transform("first"))
    df["prev_capacity_ah"] = df.set_index(["battery", "cycle"]).index.map(prev_cap)

    df["dv_dt"] = g["voltage"].diff().fillna(0.0) / g["time_s"].diff().replace(0, np.nan).fillna(1.0)
    return df
