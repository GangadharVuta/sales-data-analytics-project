import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from prophet import Prophet

# Load dataset
df = pd.read_csv("synthetic_sales_data.csv")

# Convert Date column (DD-MM-YYYY format)
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Preview dataset
print(df.head())
print(df.info())
print(df.describe())

# ---- Exploratory Data Analysis (EDA) ----

# Total sales per store
store_sales = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False)
print("\nTotal Sales by Store:\n", store_sales)

# Average sales during holiday vs non-holiday
holiday_sales = df.groupby("Holiday_Flag")["Weekly_Sales"].mean()
print("\nAverage Sales (Holiday vs Non-Holiday):\n", holiday_sales)

# Correlation heatmap
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# Sales trend over time
plt.figure(figsize=(10,5))
df.groupby("Date")["Weekly_Sales"].sum().plot()
plt.title("Weekly Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.show()

# Average Weekly Sales: Holiday vs Normal Weeks
print("\nAverage Weekly Sales:")
print(f"Normal Weeks : {round(holiday_sales[0], 2)}")
print(f"Holiday Weeks: {round(holiday_sales[1], 2)}")

# Bar Chart for Holiday vs Normal Sales
plt.figure(figsize=(6,4))
sns.barplot(x=holiday_sales.index, y=holiday_sales.values, palette="viridis")
plt.xticks([0, 1], ["Normal Week", "Holiday Week"])
plt.title("Average Weekly Sales: Normal vs Holiday")
plt.ylabel("Average Sales")
plt.show()

# Sales Trend: Holiday vs Normal Weeks
plt.figure(figsize=(12,6))

holiday_trend = df.groupby(["Date", "Holiday_Flag"])["Weekly_Sales"].sum().reset_index()

normal_weeks = holiday_trend[holiday_trend["Holiday_Flag"] == 0]
plt.plot(normal_weeks["Date"], normal_weeks["Weekly_Sales"], label="Normal Weeks", color="blue")

holiday_weeks = holiday_trend[holiday_trend["Holiday_Flag"] == 1]
plt.plot(holiday_weeks["Date"], holiday_weeks["Weekly_Sales"], "o", label="Holiday Weeks", color="red")

plt.title("Weekly Sales Trend: Normal vs Holiday Weeks")
plt.xlabel("Date")
plt.ylabel("Total Weekly Sales")
plt.legend()
plt.show()


# ---- Predictive Analytics: Sales Forecasting using Prophet ----

# Aggregate daily sales for Prophet
daily_sales = df.groupby('Date')['Weekly_Sales'].sum().reset_index()
daily_sales = daily_sales.rename(columns={'Date': 'ds', 'Weekly_Sales': 'y'})

# Initialize and fit Prophet model
model = Prophet(yearly_seasonality=True, weekly_seasonality=True)
model.fit(daily_sales)

# Create dataframe to predict next 12 weeks
future = model.make_future_dataframe(periods=12, freq='W')

# Generate forecast
forecast = model.predict(future)

# Plot forecast
fig1 = model.plot(forecast)
plt.title('Sales Forecast (Prophet Model)')
plt.xlabel('Date')
plt.ylabel('Predicted Sales')
plt.show()

# Plot forecast components
fig2 = model.plot_components(forecast)
plt.show()
