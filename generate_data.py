"""
generate_data.py
----------------
Generates a realistic synthetic UAC dataset and saves it to data/uac_data.csv.
Run once before launching the dashboard.
"""

import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

start = pd.Timestamp("2022-01-01")
end   = pd.Timestamp("2024-12-31")
dates = pd.date_range(start, end, freq="D")
n     = len(dates)

# --- Seasonal signal (annual cycle, peaks in spring/summer) ---
t = np.arange(n)
seasonal = 80 * np.sin(2 * np.pi * t / 365 - np.pi / 3) + 20 * np.sin(4 * np.pi * t / 365)

# --- Trend component (slow rise over the period) ---
trend = 0.05 * t

# --- Base daily apprehensions ---
base_apprehensions = 350 + trend + seasonal
apprehensions = np.maximum(0, base_apprehensions + np.random.normal(0, 30, n)).astype(int)

# --- CBP population accumulates; transfers drain it ---
cbp_custody = np.zeros(n, dtype=int)
transfers   = np.zeros(n, dtype=int)

cbp_custody[0] = apprehensions[0]
for i in range(1, n):
    # Transfer rate varies 30-70 % of stock
    rate = np.clip(np.random.normal(0.55, 0.1), 0.30, 0.70)
    transfers[i] = int(cbp_custody[i - 1] * rate)
    cbp_custody[i] = max(0, cbp_custody[i - 1] + apprehensions[i] - transfers[i])

# --- HHS population ---
hhs_care      = np.zeros(n, dtype=int)
discharges    = np.zeros(n, dtype=int)

hhs_care[0] = int(transfers[0] * 0.95)
for i in range(1, n):
    # Discharge rate varies 15-40 %
    d_rate = np.clip(np.random.normal(0.30, 0.08), 0.15, 0.40)
    discharges[i] = int(hhs_care[i - 1] * d_rate)
    hhs_care[i]   = max(0, hhs_care[i - 1] + transfers[i] - discharges[i])

# --- Inject realistic stress periods (higher apprehensions, lower transfers) ---
stress_periods = [
    ("2022-03-15", "2022-06-30"),   # spring surge
    ("2023-04-01", "2023-07-15"),   # spring/summer surge
    ("2024-02-01", "2024-04-30"),   # winter bump
]
for sp_start, sp_end in stress_periods:
    mask = (dates >= sp_start) & (dates <= sp_end)
    apprehensions[mask] = (apprehensions[mask] * np.random.uniform(1.2, 1.5, mask.sum())).astype(int)
    transfers[mask]     = (transfers[mask]     * np.random.uniform(0.6, 0.8, mask.sum())).astype(int)

df = pd.DataFrame({
    "Date":                                        dates,
    "Children apprehended and placed in CBP custody": apprehensions,
    "Children in CBP custody":                     cbp_custody,
    "Children transferred out of CBP custody":     transfers,
    "Children in HHS Care":                        hhs_care,
    "Children discharged from HHS Care":           discharges,
})

out_path = Path(__file__).parent / "data" / "uac_data.csv"
out_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out_path, index=False)
print(f"Dataset saved -> {out_path}  ({len(df)} rows)")
