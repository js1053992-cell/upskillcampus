"""
Project 9: Forecasting of Smart City Traffic Patterns (4 junctions)
Usage: python SmartCityTrafficForecasting.py your_dataset.csv
Expected columns: DateTime, Junction, Vehicles (ID is ignored)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

path = sys.argv[1] if len(sys.argv) > 1 else "traffic.csv"
df = pd.read_csv(path)
df.columns = [c.strip().lower() for c in df.columns]
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.sort_values(["junction", "datetime"]).reset_index(drop=True)
print(df.head(), "\nJunctions:", sorted(df["junction"].unique()))

# ---- Feature engineering (calendar + holiday + lag features) ----
try:
    import holidays
    years = df["datetime"].dt.year.unique()
    hol = holidays.India(years=years)
    df["is_holiday"] = df["datetime"].dt.date.map(lambda d: int(d in hol))
except ImportError:  # fallback if the `holidays` package is not installed
    df["is_holiday"] = 0

dt = df["datetime"].dt
df["hour"], df["dayofweek"], df["month"] = dt.hour, dt.dayofweek, dt.month
df["day"], df["is_weekend"] = dt.day, (dt.dayofweek >= 5).astype(int)
df["lag_24"] = df.groupby("junction")["vehicles"].shift(24)
df["lag_168"] = df.groupby("junction")["vehicles"].shift(168)
df = df.dropna().reset_index(drop=True)

features = ["junction", "hour", "dayofweek", "month", "day", "is_weekend", "is_holiday", "lag_24", "lag_168"]

# ---- Time-based split (last 15% of each junction = test) ----
cut = df["datetime"].quantile(0.85)
train, test = df[df["datetime"] <= cut], df[df["datetime"] > cut]
Xtr, ytr, Xte, yte = train[features], train["vehicles"], test[features], test["vehicles"]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
}

rows, preds = [], {}
for name, m in models.items():
    m.fit(Xtr, ytr)
    p = m.predict(Xte)
    preds[name] = p
    rows.append((name, np.sqrt(mean_squared_error(yte, p)), mean_absolute_error(yte, p)))

res = pd.DataFrame(rows, columns=["Model", "RMSE", "MAE"]).sort_values("RMSE")
print("\n", res.to_string(index=False))
best = res.iloc[0]["Model"]
print(f"\nBest model: {best} (RMSE = {res.iloc[0]['RMSE']:.2f})")
res.to_csv("traffic_results.csv", index=False)

# ---- Plots: average hourly pattern + forecast vs actual per junction ----
df.groupby(["hour", "junction"])["vehicles"].mean().unstack().plot(title="Average vehicles by hour")
plt.savefig("hourly_pattern.png"); plt.close()

test = test.assign(pred=preds[best])
fig, axes = plt.subplots(len(test["junction"].unique()), 1, figsize=(10, 8), sharex=True)
for ax, (j, g) in zip(np.atleast_1d(axes), test.groupby("junction")):
    g = g.tail(24 * 14)
    ax.plot(g["datetime"], g["vehicles"], label="Actual")
    ax.plot(g["datetime"], g["pred"], label="Forecast")
    ax.set_title(f"Junction {j}"); ax.legend()
plt.tight_layout(); plt.savefig("forecast_vs_actual.png"); plt.close()
