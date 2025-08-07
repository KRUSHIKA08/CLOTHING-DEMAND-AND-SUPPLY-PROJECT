import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from prophet import Prophet
from prophet.plot import plot_plotly

# Set up the page
st.set_page_config(page_title="Telangana Clothes Demand & Supply by Brand", layout="wide")
st.title("🧵 Telangana Clothes Demand & Supply - Month & Brand Analysis")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("telangana_clothes_demand_supply_full (1).csv")

df = load_data()

# Show raw data
st.subheader("📊 Raw Dataset")
st.dataframe(df)

# Summary stats
st.subheader("📌 Summary Insights")

# Total demand/supply by brand
brand_stats = df.groupby("Brand")[["Demand", "Supply"]].sum().reset_index()
max_demand_brand = brand_stats.loc[brand_stats["Demand"].idxmax(), "Brand"]
min_demand_brand = brand_stats.loc[brand_stats["Demand"].idxmin(), "Brand"]

st.markdown(f"""
- 🔝 **Most Demanded Brand**: **{max_demand_brand}**
- 🔻 **Least Demanded Brand**: **{min_demand_brand}**
""")

# Demand/supply by month across all brands
monthly_stats = df.groupby("Month")[["Demand", "Supply"]].sum().reset_index()
max_month = monthly_stats.loc[monthly_stats["Demand"].idxmax(), "Month"]
min_month = monthly_stats.loc[monthly_stats["Demand"].idxmin(), "Month"]

st.markdown(f"""
- 📈 **Month with Highest Demand**: **{max_month}**
- 📉 **Month with Lowest Demand**: **{min_month}**
""")

# -------------------------------
# Graphs
# -------------------------------
st.subheader("📈 Visual Analysis")

# Line Chart: Monthly Demand & Supply
st.markdown("#### 🔹 Line Chart - Total Monthly Demand vs Supply")
st.line_chart(monthly_stats.set_index("Month"))

# Bar Chart: Demand per Brand
st.markdown("#### 🔹 Bar Chart - Total Demand per Brand")
fig_bar_brand = px.bar(brand_stats, x="Brand", y="Demand", title="Brand-wise Total Demand", color="Brand")
st.plotly_chart(fig_bar_brand, use_container_width=True)

# Pie Chart: Demand by Brand
st.markdown("#### 🔹 Pie Chart - Demand Distribution by Brand")
fig_pie = px.pie(brand_stats, names="Brand", values="Demand", title="Brand-wise Demand Share")
st.plotly_chart(fig_pie)

# Area Chart: Brand-wise Monthly Trend
st.markdown("#### 🔹 Area Chart - Monthly Demand per Brand")
selected_brand = st.selectbox("Choose a brand to see monthly trend:", df["Brand"].unique())
filtered = df[df["Brand"] == selected_brand]
st.area_chart(filtered.set_index("Month")[["Demand", "Supply"]])

# Interactive filters
st.subheader("🔎 Explore Brand & Month Data")
brand = st.selectbox("Select Brand", df["Brand"].unique(), key="brand_select")
month = st.selectbox("Select Month", df["Month"].unique(), key="month_select")
filtered_data = df[(df["Brand"] == brand) & (df["Month"] == month)]
st.write(f"**Demand & Supply for {brand} in {month}:**")
st.write(filtered_data)

# Forecast using Prophet
st.subheader("📈 Forecast Future Demand (Prophet)")

# Prepare data for Prophet
brand_monthly = df[df["Brand"] == selected_brand].groupby("Month")[["Demand"]].sum().reset_index()

# Sort months correctly
month_order = ['January', 'February', 'March', 'April', 'May', 'June',
               'July', 'August', 'September', 'October', 'November', 'December']
brand_monthly["Month"] = pd.Categorical(brand_monthly["Month"], categories=month_order, ordered=True)
brand_monthly = brand_monthly.sort_values("Month")

# Convert to Prophet format
prophet_df = brand_monthly.copy()
prophet_df["ds"] = pd.to_datetime("2025-" + (brand_monthly.index+1).astype(str) + "-01")
prophet_df["y"] = prophet_df["Demand"]
prophet_df = prophet_df[["ds", "y"]]

# Fit model
model = Prophet()
model.fit(prophet_df)

# Forecast 12 months
future = model.make_future_dataframe(periods=12, freq='MS')
forecast = model.predict(future)

# Show forecast
st.markdown(f"#### 🔮 Demand Forecast for **{selected_brand}**")
fig_forecast = plot_plotly(model, forecast)
st.plotly_chart(fig_forecast)

# End
