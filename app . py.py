import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Page setup
st.set_page_config(
    page_title="Weather Analysis Dashboard",
    page_icon="🌦️",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    data = pd.read_csv("Maham_Weather_Analysis_Cleaned.csv")
    data["time"] = pd.to_datetime(data["time"])
    return data

df = load_data()

# Styling
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e0f7fa, #e8eaf6, #fce4ec);
}
[data-testid="stMetric"] {
    background: white;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

sns.set_theme(style="whitegrid")

# Dashboard heading
st.title("🌦️ Comparative Weather Analysis Dashboard")
st.subheader("Pakistan, India and China | 2022–2025")
st.write("Explore weather patterns, temperature, rainfall and climate trends across nine cities.")

# Sidebar filters
st.sidebar.title("🔎 Dashboard Filters")

if st.sidebar.button("🔄 Reset Filters"):
    st.rerun()

countries = st.sidebar.multiselect(
    "Select Countries",
    sorted(df["country"].dropna().unique()),
    default=sorted(df["country"].dropna().unique())
)

available_cities = sorted(
    df[df["country"].isin(countries)]["city"].dropna().unique()
)

cities = st.sidebar.multiselect(
    "Select Cities",
    available_cities,
    default=available_cities
)

min_date = df["time"].min().date()
max_date = df["time"].max().date()

date_range = st.sidebar.date_input(
    "Select Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

temp_min = float(df["temperature_2m_mean"].min())
temp_max = float(df["temperature_2m_mean"].max())

temperature = st.sidebar.slider(
    "Average Temperature Range (°C)",
    min_value=temp_min,
    max_value=temp_max,
    value=(temp_min, temp_max)
)

search = st.sidebar.text_input("Search City or Country")

# Apply filters
filtered = df.copy()

filtered = filtered[
    filtered["country"].isin(countries)
    & filtered["city"].isin(cities)
]

if len(date_range) == 2:
    filtered = filtered[
        (filtered["time"].dt.date >= date_range[0])
        & (filtered["time"].dt.date <= date_range[1])
    ]

filtered = filtered[
    filtered["temperature_2m_mean"].between(
        temperature[0], temperature[1]
    )
]

if search:
    filtered = filtered[
        filtered["city"].str.contains(search, case=False, na=False)
        | filtered["country"].str.contains(search, case=False, na=False)
    ]

st.markdown("---")
st.success(f"Showing {len(filtered):,} records after applying filters.")

if filtered.empty:
    st.warning("No data found. Please change your filters.")
    st.stop()

# KPI cards
st.header("📊 Key Performance Indicators")

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric("Average Temperature", f"{filtered['temperature_2m_mean'].mean():.1f} °C")
k2.metric("Maximum Temperature", f"{filtered['temperature_2m_max'].max():.1f} °C")
k3.metric("Total Rainfall", f"{filtered['precipitation_sum'].sum():.1f} mm")
k4.metric("Average Wind Speed", f"{filtered['wind_speed_10m_max'].mean():.1f} km/h")
k5.metric("Total Records", f"{len(filtered):,}")

st.markdown("---")
st.header("📈 Weather Visualizations")

# Chart 1: Bar chart
st.subheader("1. Average Temperature by City")
fig1, ax1 = plt.subplots(figsize=(10, 5))
bar_data = filtered.groupby("city")["temperature_2m_mean"].mean().sort_values()
bar_data.plot(kind="bar", ax=ax1)
ax1.set_ylabel("Temperature (°C)")
ax1.set_xlabel("City")
plt.xticks(rotation=45)
st.pyplot(fig1)
plt.close(fig1)

# Chart 2: Histogram
st.subheader("2. Temperature Distribution")
fig2, ax2 = plt.subplots(figsize=(10, 5))
sns.histplot(filtered["temperature_2m_mean"], bins=30, kde=True, ax=ax2)
ax2.set_xlabel("Average Temperature (°C)")
st.pyplot(fig2)
plt.close(fig2)

# Chart 3: Line chart
st.subheader("3. Temperature Trend Over Time")
fig3, ax3 = plt.subplots(figsize=(10, 5))
line_data = filtered.groupby("time")["temperature_2m_mean"].mean()
ax3.plot(line_data.index, line_data.values)
ax3.set_xlabel("Date")
ax3.set_ylabel("Temperature (°C)")
plt.xticks(rotation=45)
st.pyplot(fig3)
plt.close(fig3)

# Chart 4: Scatter plot
st.subheader("4. Temperature vs Rainfall")
fig4, ax4 = plt.subplots(figsize=(10, 5))
sns.scatterplot(
    data=filtered,
    x="temperature_2m_mean",
    y="precipitation_sum",
    hue="country",
    ax=ax4
)
st.pyplot(fig4)
plt.close(fig4)

# Chart 5: Box plot
st.subheader("5. Temperature Variation by Country")
fig5, ax5 = plt.subplots(figsize=(10, 5))
sns.boxplot(
    data=filtered,
    x="country",
    y="temperature_2m_mean",
    ax=ax5
)
st.pyplot(fig5)
plt.close(fig5)

# Chart 6: Correlation heatmap
st.subheader("6. Weather Features Correlation Heatmap")
fig6, ax6 = plt.subplots(figsize=(10, 7))
numeric_data = filtered.select_dtypes(include="number")
sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax6
)
st.pyplot(fig6)
plt.close(fig6)

# Chart 7: Cumulative rainfall area chart
st.subheader("7. Cumulative Rainfall Over Time")
fig7, ax7 = plt.subplots(figsize=(10, 5))
rain_data = (
    filtered.sort_values("time")
    .groupby("time")["precipitation_sum"]
    .sum()
    .cumsum()
)
ax7.fill_between(rain_data.index, rain_data.values, alpha=0.5)
ax7.plot(rain_data.index, rain_data.values)
ax7.set_xlabel("Date")
ax7.set_ylabel("Cumulative Rainfall (mm)")
plt.xticks(rotation=45)
st.pyplot(fig7)
plt.close(fig7)

# Chart 8: Count plot
st.subheader("8. Number of Weather Records by Country")
fig8, ax8 = plt.subplots(figsize=(10, 5))
sns.countplot(data=filtered, x="country", ax=ax8)
st.pyplot(fig8)
plt.close(fig8)

# Chart 9: Violin plot
st.subheader("9. Temperature Distribution by City")
fig9, ax9 = plt.subplots(figsize=(12, 5))
sns.violinplot(
    data=filtered,
    x="city",
    y="temperature_2m_mean",
    ax=ax9
)
plt.xticks(rotation=45)
st.pyplot(fig9)
plt.close(fig9)

# Chart 10: Pie chart
st.subheader("10. Weather Records by Country")
fig10, ax10 = plt.subplots(figsize=(7, 7))
country_counts = filtered["country"].value_counts()
ax10.pie(
    country_counts.values,
    labels=country_counts.index,
    autopct="%1.1f%%",
    startangle=90
)
ax10.axis("equal")
st.pyplot(fig10)
plt.close(fig10)

# Footer
st.markdown("---")
st.markdown(
    "🌍 **Data Source:** Open-Meteo Historical Weather API | ERA5 Reanalysis"
)
st.caption("Weather Analysis Project | 2022–2025")


st.markdown("---")
st.markdown("**Created by: Maham Khalid**")
