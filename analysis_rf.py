"""
analysis_rf.py
RandomForest baseline for hourly energy forecasting.
"""
import os, json
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
sns.set(style="whitegrid")
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

BASE = Path(__file__).resolve().parent
data_path = BASE / "data" / "energy_hourly_2021_2023.csv"
df = pd.read_csv(data_path, parse_dates=["ds"]).sort_values("ds").reset_index(drop=True)

out = BASE / "outputs"
out.mkdir(exist_ok=True)

# Plot full trend
plt.figure(figsize=(12,4))
plt.plot(df["ds"], df["consumption_MW"], linewidth=0.5)
plt.title("Hourly Energy Consumption (2021-2023)")
plt.xlabel("Date"); plt.ylabel("Consumption (MW)")
plt.tight_layout()
plt.savefig(out / "consumption_trend.png", dpi=200)
plt.close()

# Train/test split
H = 24*7
train = df.iloc[:-H].copy()
test = df.iloc[-H:].copy()

# Feature engineering
def create_lag_features(df_in):
    df_local = df_in.copy()
    lags = [1,24,168]
    for lag in lags:
        df_local[f"lag_{lag}"] = df_local["consumption_MW"].shift(lag)
    df_local["rolling_24_mean"] = df_local["consumption_MW"].shift(1).rolling(window=24).mean()
    df_local["rolling_168_mean"] = df_local["consumption_MW"].shift(1).rolling(window=168).mean()
    df_local["hour"] = df_local["ds"].dt.hour
    df_local["weekday"] = df_local["ds"].dt.weekday
    return df_local

df_feats = create_lag_features(df).dropna().reset_index(drop=True)

train_feats = df_feats[df_feats["ds"] < train["ds"].iloc[-1]]
test_feats = df_feats[df_feats["ds"].isin(test["ds"])]

feature_cols = [c for c in df_feats.columns if c.startswith("lag_") or c.startswith("rolling_")] + ["hour","weekday","temp_C"]
X_train, y_train = train_feats[feature_cols], train_feats["consumption_MW"]
X_test, y_test = test_feats[feature_cols], test_feats["consumption_MW"]

# Train RandomForest
rf = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# Metrics
rmse = mean_squared_error(y_test, pred_rf, squared=False)
mae = mean_absolute_error(y_test, pred_rf)
metrics = {"rf_rmse": float(rmse), "rf_mae": float(mae)}

# Forecast plot
plt.figure(figsize=(12,4))
plt.plot(test_feats["ds"], y_test, label="Actual")
plt.plot(test_feats["ds"], pred_rf, label="RF Forecast")
plt.legend(); plt.title("RandomForest Forecast vs Actual (7-day horizon)")
plt.tight_layout()
plt.savefig(out / "forecast_rf.png", dpi=200)
plt.close()

# Feature importance plot
importances = rf.feature_importances_
feat_imp = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
names, vals = zip(*feat_imp[:10])
plt.figure(figsize=(8,5))
sns.barplot(x=vals, y=names)
plt.title("RandomForest Feature Importances (top 10)")
plt.tight_layout()
plt.savefig(out / "feature_importance.png", dpi=200)
plt.close()

# Save metrics
with open(out / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("RF analysis complete. Metrics:", metrics)
