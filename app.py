import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
from datetime import datetime
import folium
from streamlit_folium import st_folium
import base64
import requests
# Weather API helper
def get_weather_data(lat, lon):
    url = (
        f"https://api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&daily=temperature_2m_max,temperature_2m_min,precipitation_sum,windspeed_10m_max&timezone=auto"
    )
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        df_weather = pd.DataFrame({
            "date": pd.to_datetime(data["daily"]["time"]),
            "temp_max": data["daily"]["temperature_2m_max"],
            "temp_min": data["daily"]["temperature_2m_min"],
            "precipitation": data["daily"]["precipitation_sum"],
            "wind_speed": data["daily"]["windspeed_10m_max"]
        })
        return df_weather
    except Exception as e:
        st.error(f"Weather API error: {e}")
        return pd.DataFrame()

NYC_LAT = 40.7128
NYC_LON = -74.0060

# ====================================================
# CONFIGURATION + THEME
# ====================================================
st.set_page_config(page_title="Smart City Waste Dashboard", layout="wide")

# Initialize theme state
if 'theme' not in st.session_state:
    st.session_state.theme = "light"

with st.sidebar:
    if st.button("Toggle Theme 🌓"):
        st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"

    if st.session_state.theme == "dark":
        st.markdown("""
            <style>
                .stApp {
                    background-color: #1E1E1E;
                    color: #FFFFFF;
                }
                .stTextArea textarea {
                    background-color: #2D2D2D;
                    color: #FFFFFF;
                }
            </style>
        """, unsafe_allow_html=True)
    st.sidebar.subheader("🌤️ Live Weather")

    weather_df = get_weather_data(NYC_LAT, NYC_LON)

    if not weather_df.empty:
        today = weather_df.iloc[0]
        st.sidebar.metric("Max Temp", f"{today['temp_max']} °C")
        st.sidebar.metric("Min Temp", f"{today['temp_min']} °C")
        st.sidebar.metric("Rainfall", f"{today['precipitation']} mm")
        st.sidebar.metric("Wind Speed", f"{today['wind_speed']} km/h")
    else:
        st.sidebar.warning("Weather data unavailable.")


# ====================================================
# SAFE DATA LOADING
# ====================================================
df = pd.read_csv("datasets/USA_dataset.csv")
df.columns = df.columns.str.lower()

# Validate month column
if "month" not in df.columns:
    st.error("❌ 'month' column missing in dataset!")
    st.stop()

# Parse month with explicit format
month_raw = df["month"].astype(str).str.strip()

# Initialize parsed dates as all NaT (Not a Time)
parsed = pd.Series(pd.NaT, index=month_raw.index)

# Try common date formats one by one
date_formats = ['%Y/%m', '%Y-%m', '%Y-%m-%d', '%Y/%m/%d', '%m/%Y']
for date_format in date_formats:
    # Only try to parse still-unparsed dates
    mask = parsed.isna()
    if not mask.any():
        break
        
    try:
        parsed[mask] = pd.to_datetime(
            month_raw[mask], 
            format=date_format, 
            errors='coerce'
        )
    except:
        continue

# Final fallback for any remaining unparsed dates
mask = parsed.isna()
if mask.any():
    parsed[mask] = pd.to_datetime(month_raw[mask], errors='coerce')

# Assign back to dataframe
df["month"] = parsed

# Validate we have valid dates
if df["month"].isna().any():
    st.warning(f"⚠️ {df['month'].isna().sum()} rows have invalid dates and will be dropped.")
    df = df.dropna(subset=["month"])

# Convert numeric columns
num_cols = [
    'refusetonscollected', 'papertonscollected', 'mgptonscollected',
    'resorganicstons', 'schoolorganicstons', 'leavesorganictons',
    'xmastreetons', 'otherorganicstons'
]
for c in num_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    else:
        df[c] = np.nan

# Weather Data Integration
@st.cache_data
def get_weather_data(start_date, end_date):
    # Simulated weather data (replace with actual API call if available)
    dates = pd.date_range(start=start_date, end=end_date, freq='M')
    weather_data = pd.DataFrame({
        'month': dates,
        'temperature': 20 + 10 * np.sin(2 * np.pi * np.arange(len(dates)) / 12),  # Seasonal pattern
        'precipitation': 50 + 30 * np.sin(2 * np.pi * np.arange(len(dates)) / 12),  # Seasonal pattern
        'humidity': 60 + 20 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)  # Seasonal pattern
    })
    return weather_data

# Get weather data
date_range = pd.date_range(df['month'].min(), df['month'].max(), freq='M')
weather_df = get_weather_data(date_range.min(), date_range.max())

# Merge weather data with main dataset
df = pd.merge(df, weather_df, on='month', how='left')

# Feature Engineering
df["organics_total"] = (
    df[['resorganicstons','schoolorganicstons','leavesorganictons','xmastreetons','otherorganicstons']]
    .fillna(0).sum(axis=1)
)
df["recyclables_total"] = (
    df['papertonscollected'].fillna(0) +
    df['mgptonscollected'].fillna(0) +
    df['organics_total'].fillna(0)
)
df["total_tons"] = df['refusetonscollected'].fillna(0) + df['recyclables_total']
df["recycle_share"] = np.where(df["total_tons"] > 0, df["recyclables_total"] / df["total_tons"], 0)

# ====================================================
# LOAD ML MODELS
# ====================================================
try:
    model_total = joblib.load("models/xgb_total.pkl")
    model_share = joblib.load("models/xgb_share.pkl")
except Exception as e:
    st.error(f"⚠️ Model loading error: {e}")
    st.stop()

# ====================================================
# UI HEADER
# ====================================================
st.title("🏙️ Smart City Waste Management & Forecasting Dashboard")

# ====================================================
# DOWNLOAD RAW DATA
# ====================================================
def get_csv_download_link(df, filename):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}.csv">📥 Download {filename}</a>'

st.sidebar.markdown("### Download Raw Dataset")
st.sidebar.markdown(get_csv_download_link(df, "waste_data"), unsafe_allow_html=True)

# ====================================================
# SIDEBAR CONTROLS
# ====================================================
boroughs = ["All"] + sorted(df["borough"].unique())
borough = st.sidebar.selectbox("Select Borough", boroughs)
horizon = st.sidebar.slider("Forecast Months", 1, 12, 6)

# Extract year and month before filtering
df["year"] = df["month"].dt.year
df["month_num"] = df["month"].dt.month

# Filter by borough
view = df.copy() if borough == "All" else df[df["borough"] == borough]

if view.empty:
    st.warning("No data available for this borough.")
    st.stop()

# ====================================================
# KPI CARDS
# ====================================================
last = view.sort_values("month").iloc[-1]
col1, col2, col3 = st.columns(3)
col1.metric("Total Waste (tons)", f"{last['total_tons']:.1f}")
col2.metric("Recyclables (tons)", f"{last['recyclables_total']:.1f}")
col3.metric("Recycle Share (%)", f"{last['recycle_share']*100:.2f}")

# ====================================================
# 📉 HISTORICAL YEAR-TO-YEAR COMPARISON
# ====================================================
st.subheader("📉 Historical Yearly Comparison by Month")

yearly_trend = view.groupby(["year", "month_num"])["total_tons"].sum().reset_index()

fig_yearly = px.line(
    yearly_trend,
    x="month_num",
    y="total_tons",
    color="year",
    title="Monthly Waste Comparison Across Years",
    labels={"month_num": "Month", "total_tons": "Total Waste"}
)
fig_yearly.update_layout(
    hovermode="x unified",
    xaxis=dict(tickmode='array', ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
               tickvals=list(range(1, 13)))
)
st.plotly_chart(fig_yearly, width='stretch')

# ====================================================
# 🌡️ HEATMAP VIEW
# ====================================================
st.subheader("🌡️ Year-Month Waste Heatmap")

heatmap_data = view.pivot_table(
    index="year", columns="month_num", values="total_tons", aggfunc="sum"
)

fig_heat = px.imshow(
    heatmap_data,
    labels=dict(x="Month", y="Year", color="Total Waste"),
    title="Waste Intensity Heatmap"
)
fig_heat.update_layout(
    xaxis=dict(
        tickmode='array',
        ticktext=['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'],
        tickvals=list(range(12))
    )
)
st.plotly_chart(fig_heat, width='stretch')

# ====================================================
# 📈 ROLLING TREND (12-MONTH MOVING AVERAGE)
# ====================================================
st.subheader("🌡️ Weather Impact Analysis")

# Create weather impact visualization
# Multiple weather metrics
fig_weather = go.Figure()

# Normalize the values for comparison
temp_norm = (view['temperature'] - view['temperature'].min()) / (view['temperature'].max() - view['temperature'].min())
waste_norm = (view['total_tons'] - view['total_tons'].min()) / (view['total_tons'].max() - view['total_tons'].min())
precip_norm = (view['precipitation'] - view['precipitation'].min()) / (view['precipitation'].max() - view['precipitation'].min())

fig_weather.add_trace(go.Scatter(x=view['month'], y=temp_norm, name='Temperature', line=dict(color='red')))
fig_weather.add_trace(go.Scatter(x=view['month'], y=waste_norm, name='Waste', line=dict(color='blue')))
fig_weather.add_trace(go.Scatter(x=view['month'], y=precip_norm, name='Precipitation', line=dict(color='green')))

fig_weather.update_layout(
    title="Normalized Weather Patterns vs Waste Generation",
    yaxis_title="Normalized Value",
    xaxis_title="Date"
)
st.plotly_chart(fig_weather, width='stretch')

st.subheader("📈 Rolling 12-Month Trend")

rolling_df = (
    view.sort_values("month")
    .set_index("month")["total_tons"]
    .rolling(12, min_periods=1)
    .mean()
    .reset_index()
)

fig_roll = px.line(
    rolling_df,
    x="month",
    y="total_tons",
    title="12-Month Moving Average of Total Waste"
)
st.plotly_chart(fig_roll, width='stretch')

# ====================================================
# 🗺️ MAP + 🔮 PROPHET FORECAST TABS
# ====================================================
tab1, tab2 = st.tabs(["🗺️ Map View", "🔮 Prophet Forecast"])

with tab1:
    st.subheader("📍 Waste Distribution Map")

    map_data = df.groupby(['borough', 'communitydistrict'])[['total_tons', 'recyclables_total']].mean().reset_index()

    m = folium.Map(location=[40.7128, -74.0060], zoom_start=10)

    for idx, row in map_data.iterrows():
        lat = 40.7128 + (idx * 0.01)
        lon = -74.0060 + (idx * 0.01)

        folium.CircleMarker(
            location=[lat, lon],
            radius=max(row['total_tons'] / 1000, 3),
            popup=f"{row['borough']} - {row['communitydistrict']}<br>"
                  f"Total: {row['total_tons']:.1f}<br>"
                  f"Recyclables: {row['recyclables_total']:.1f}",
            color='red',
            fill=True
        ).add_to(m)

    st_folium(m, width=1000, returned_objects=[])

with tab2:
    st.subheader("🔮 Prophet Forecast (Overall Trend)")

    # Prepare data
    prophet_data = view.groupby("month")["total_tons"].sum().reset_index()
    prophet_data.columns = ["ds", "y"]

    p = Prophet(yearly_seasonality=True)
    p.fit(prophet_data)

    future = p.make_future_dataframe(periods=horizon, freq="ME")
    forecast = p.predict(future)

    fig_prophet = go.Figure()
    fig_prophet.add_trace(go.Scatter(x=prophet_data["ds"], y=prophet_data["y"], name="Historical"))
    fig_prophet.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], name="Forecast"))
    fig_prophet.update_layout(title="Prophet Forecast of Total Waste")
    fig_prophet.update_layout(
        xaxis_title="Date",
        yaxis_title="Total Waste (tons)",
        hovermode="x unified"
    )
    st.plotly_chart(fig_prophet, width='stretch')

    # Show forecast components if requested
    if st.checkbox("Show Forecast Components"):
        st.write("### Forecast Components")
        fig_comp = p.plot_components(forecast)
        st.pyplot(fig_comp)

# ====================================================
# XGBOOST PREDICTION (using your trained models)
# ====================================================
def build_future(df_full, horizon=6):
    """Build future dataframe with weather features for forecasting."""
    last_date = df_full["month"].max()
    months = pd.date_range(last_date + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")
    
    # Generate weather patterns based on seasonal cycles
    rows = []
    for (b, cd), g in df_full.groupby(["borough", "communitydistrict"]):
        g = g.sort_values("month")
        
        # Calculate lagged features
        lag1 = g.iloc[-1]["total_tons"]
        lag12 = g[g["month"] == (g.iloc[-1]["month"] - pd.DateOffset(years=1))]
        lag12 = lag12["total_tons"].iloc[0] if len(lag12) else np.nan
        roll = g["total_tons"].tail(3).mean()
        
        for idx, m in enumerate(months):
            # Generate seasonal weather patterns
            month_num = m.month
            seasonal_factor = 2 * np.pi * month_num / 12
            
            # Weather features with seasonal patterns
            temp = 20 + 10 * np.sin(seasonal_factor)  # Temperature: 10-30°C seasonal cycle
            precip = 50 + 30 * np.sin(seasonal_factor)  # Precipitation: 20-80mm seasonal cycle
            humid = 60 + 20 * np.sin(seasonal_factor)  # Humidity: 40-80% seasonal cycle
            
            rows.append({
                "month": m,
                "borough": b,
                "communitydistrict": cd,
                "lag_1": lag1,
                "lag_12": lag12,
                "roll_mean_3": roll,
                "month_num": month_num,
                "year": m.year,
                "month_sin": np.sin(seasonal_factor),
                "month_cos": np.cos(seasonal_factor),
                "refusetonscollected": np.nan,
                "papertonscollected": np.nan,
                "mgptonscollected": np.nan,
                "organics_total": np.nan,
                "recyclables_total": np.nan,
                "temperature": temp,
                "precipitation": precip,
                "humidity": humid
            })
            

    return pd.DataFrame(rows)

future = build_future(view, horizon)

feature_cols = [
    "borough", "communitydistrict",
    "lag_1", "lag_12", "roll_mean_3",
    "month_sin", "month_cos", "month_num", "year",
    "refusetonscollected", "papertonscollected", "mgptonscollected",
    "organics_total", "recyclables_total",
    "temperature", "precipitation", "humidity"
]

future["pred_total_tons"] = model_total.predict(future[feature_cols])
future["pred_recycle_share"] = model_share.predict(future[feature_cols]).clip(0, 1)
future["pred_recyclables"] = future["pred_total_tons"] * future["pred_recycle_share"]
future["pred_nonrecyclables"] = future["pred_total_tons"] - future["pred_recyclables"]

city = future.groupby("month")[["pred_total_tons", "pred_recyclables", "pred_nonrecyclables"]].sum().reset_index()

st.subheader("📦 XGBoost Forecast Composition")

fig2 = go.Figure()
fig2.add_trace(go.Bar(x=city["month"], y=city["pred_recyclables"], name="Recyclables"))
fig2.add_trace(go.Bar(x=city["month"], y=city["pred_nonrecyclables"], name="Non-Recyclables"))
fig2.update_layout(barmode="stack", title="Forecast Composition")
st.plotly_chart(fig2, width='stretch')

st.subheader("📊 Forecast Table")
formatted_city = city.copy()
formatted_city['month'] = formatted_city['month'].dt.strftime('%Y-%m')
for col in ['pred_total_tons', 'pred_recyclables', 'pred_nonrecyclables']:
    formatted_city[col] = formatted_city[col].round(2)
st.dataframe(formatted_city, width='stretch')

# Add forecast download button
st.sidebar.markdown("### Download Forecast")
st.sidebar.markdown(get_csv_download_link(formatted_city, "waste_forecast"), unsafe_allow_html=True)
