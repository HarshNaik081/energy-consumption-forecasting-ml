"""
analysis_rf_full_generator.py
Generates the full hourly dataset (2021-2023) and runs RandomForest baseline analysis.
"""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

BASE = Path(__file__).resolve().parent
data_dir = BASE / "data"
out_dir = BASE / "outputs"
data_dir.mkdir(exist_ok=True)
out_dir.mkdir(exist_ok=True)

# Generate full hourly dataset (2021-01-01 to 2023-12-31)
dates = pd.date_range("2021-01-01", "2023-12-31 23:00:00", freq="h")
n = len(dates)
rng = np.random.default_rng(12345)

hour = dates.hour
weekday = dates.weekday
dayofyear = dates.dayofyear

daily = 50 + 30 * np.sin((hour - 8) / 24 * 2 * np.pi)
weekly = 5 * np.where(weekday < 5, 1.0, 0.85)
yearly = 10 * np.sin(2 * np.pi * (dayofyear / 365.25))
trend = 0.0015 * np.arange(n)
temp = 20 + 8 * np.sin(2 * np.pi * (dates.hour / 24.0 - 0.3)) + 4 * np.sin(2 * np.pi * (dates.dayofyear / 365.25))
noise = rng.normal(0, 4, n)
base = 180

consumption = base + daily * weekly + yearly + trend + 0.7 * (25 - temp) + noise
consumption = np.maximum(consumption, 2)

df = pd.DataFrame({
    "ds": dates,
    "consumption_MW": consumption,
    "temp_C": temp,
    "hour": dates.hour,
    "weekday": dates.weekday,
    "dayofyear": dates.dayofyear
})

data_path = data_dir / "energy_hourly_2021_2023.csv"
df.to_csv(data_path, index=False)
print("Dataset saved to", data_path)

# Run RF analysis
subprocess.run([sys.executable, str(BASE / "analysis_rf.py")], check=True)
