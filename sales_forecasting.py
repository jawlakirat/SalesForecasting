import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Load dataset
df = pd.read_csv("../dataset/superstore_sales.csv", parse_dates=["Order Date"])

# Basic cleaning
df = df.dropna(subset=["Sales"])
df["Month"] = df["Order Date"].dt.to_period("M")

# Monthly aggregation
monthly_sales = df.groupby("Month")["Sales"].sum().reset_index()
monthly_sales["Month"] = monthly_sales["Month"].dt.to_timestamp()

# Plot historical trend
plt.figure(figsize=(10,5))
plt.plot(monthly_sales["Month"], monthly_sales["Sales"])
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.grid(True)
plt.show()

# Forecasting using Exponential Smoothing
model = ExponentialSmoothing(
    monthly_sales["Sales"],
    trend="add",
    seasonal="add",
    seasonal_periods=12
).fit()

forecast = model.forecast(6)  # Predict next 6 months

# Plot forecast
plt.figure(figsize=(10,5))
plt.plot(monthly_sales["Month"], monthly_sales["Sales"], label="Historical")
plt.plot(pd.date_range(monthly_sales["Month"].iloc[-1], periods=6, freq="M"),
         forecast, label="Forecast", linestyle="--")
plt.title("Sales Forecast")
plt.legend()
plt.grid(True)
plt.show()

print("Forecasted Sales for Next 6 Months:")
print(forecast)
