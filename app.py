import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# Set up the page
st.set_page_config(page_title="Telangana Clothes Demand & Supply by Brand", layout="wide")
st.title("🧥 Telangana Clothes Demand & Supply - Month & Brand Analysis")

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
brand = st.selectbox("Select Brand", df["Brand"].unique())
month = st.selectbox("Select Month", df["Month"].unique())
filtered_data = df[(df["Brand"] == brand) & (df["Month"] == month)]
st.write(f"**Demand & Supply for {brand} in {month}:**")
st.write(filtered_data)

