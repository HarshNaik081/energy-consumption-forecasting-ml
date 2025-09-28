"""
analysis_prophet_optional.py
Requires: pip install prophet
"""
import os, json
from pathlib import Path
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
df = pd.read_csv(BASE/"data"/"energy_hourly_2021_2023.csv", parse_dates=["ds"])
H = 24*7
train, test = df.iloc[:-H], df.iloc[-H:]

m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
m.add_regressor("temp_C")
train_p = train[["ds","consumption_MW","temp_C"]].rename(columns={"consumption_MW":"y"})
m.fit(train_p)

future = m.make_future_dataframe(periods=H, freq="H")
future = future.merge(df[["ds","temp_C"]], on="ds", how="left")
forecast = m.predict(future)
pred = forecast.set_index("ds")["yhat"].loc[test["ds"]].values

rmse = mean_squared_error(test["consumption_MW"], pred, squared=False)
mae = mean_absolute_error(test["consumption_MW"], pred)
out = BASE/"outputs"; out.mkdir(exist_ok=True)

plt.figure(figsize=(12,4))
plt.plot(test["ds"], test["consumption_MW"], label="Actual")
plt.plot(test["ds"], pred, label="Prophet Forecast")
plt.legend(); plt.title("Prophet Forecast vs Actual (7-day horizon)")
plt.tight_layout()
plt.savefig(out/"forecast_prophet.png", dpi=200)

with open(out/"metrics_prophet.json","w") as f:
    json.dump({"prophet_rmse": float(rmse), "prophet_mae": float(mae)}, f)
print("Prophet done:", {"rmse":rmse,"mae":mae})
