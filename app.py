import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error

st.set_page_config(page_title="Rossmann Retail Demand Forecasting", layout="wide")

st.markdown(
    """
    <style>
    /* Agranda los iconos y botones de la barra de Plotly */
    .modebar-btn {
        transform: scale(1.35);
        margin: 0 6px !important;
    }
    .modebar-btn svg {
        fill: #cbd5e1 !important;
    }
    .modebar-btn:hover svg {
        fill: #38bdf8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Retail Demand Forecasting & Inventory Optimization (Rossmann)")
st.markdown(
    "End-to-end **ETL + XGBoost** pipeline built on real **Rossmann Store Sales** data. "
    "Merges transactional sales with store metadata, engineers time-series features, and calculates "
    "dynamic **Safety Stock** and **Reorder Points (ROP)**."
)

# 1. EXTRACT & TRANSFORM (ETL)
@st.cache_data
def load_and_clean_data():
    # Pandas lee el .zip directamente sin descomprimirlo
    train = pd.read_csv("data/train.csv.zip", low_memory=False)
    store = pd.read_csv("data/store.csv")

    # Join relacional entre ventas y metadatos de tienda
    df = pd.merge(train, store, on="Store", how="left")

    # Limpieza de tipos y fechas
    df["Date"] = pd.to_datetime(df["Date"])
    df["StateHoliday"] = df["StateHoliday"].astype(str)

    # Filtrar solo días abiertos con ventas válidas (evita distorsionar el pronóstico)
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

    # Imputación de nulos en distancia de competencia con la mediana
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    return df.sort_values(["Store", "Date"]).reset_index(drop=True)

df_all = load_and_clean_data()

# Sidebar controls
st.sidebar.header("Model & Inventory Parameters")
available_stores = sorted(df_all["Store"].unique())[:50]  # Primeras 50 tiendas para navegación ágil
selected_store = st.sidebar.selectbox("Select Store ID", available_stores, index=0)
lead_time = st.sidebar.slider("Supplier Lead Time (days)", min_value=1, max_value=30, value=7)
service_level = st.sidebar.select_slider(
    "Target Service Level", options=["90%", "95%", "98%", "99%"], value="95%"
)
z_scores = {"90%": 1.28, "95%": 1.65, "98%": 2.05, "99%": 2.33}
z = z_scores[service_level]

# Filtrar tienda seleccionada y mostrar metadata
df_store = df_all[df_all["Store"] == selected_store].copy()
store_type = df_store["StoreType"].iloc[0]
assortment = df_store["Assortment"].iloc[0]
comp_dist = df_store["CompetitionDistance"].iloc[0]

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Store Metadata**\n"
    f"- **Store Type:** `{store_type}`\n"
    f"- **Assortment:** `{assortment}`\n"
    f"- **Nearest Competitor:** `{comp_dist:,.0f} m`"
)

# 2 & 3. FEATURE ENGINEERING Y ENTRENAMIENTO EN CACHÉ
@st.cache_data
def train_store_model(df_all, store_id):
    df_s = df_all[df_all["Store"] == store_id].copy()

    df_s["dayofweek"] = df_s["Date"].dt.dayofweek
    df_s["month"] = df_s["Date"].dt.month
    df_s["year"] = df_s["Date"].dt.year
    df_s["is_state_holiday"] = (df_s["StateHoliday"] != "0").astype(int)

    df_s["lag_7"] = df_s["Sales"].shift(7)
    df_s["lag_14"] = df_s["Sales"].shift(14)
    df_s["rolling_mean_7"] = df_s["Sales"].shift(1).rolling(7).mean()
    df_s["rolling_std_7"] = df_s["Sales"].shift(1).rolling(7).std()

    df_s = df_s.dropna(subset=["lag_7", "lag_14", "rolling_mean_7", "rolling_std_7"]).reset_index(drop=True)

    features = [
        "dayofweek", "month", "year", "Promo", "SchoolHoliday",
        "is_state_holiday", "lag_7", "lag_14", "rolling_mean_7", "rolling_std_7"
    ]

    split_idx = len(df_s) - 60
    train_df, test_df = df_s.iloc[:split_idx], df_s.iloc[split_idx:].copy()

    model = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    model.fit(train_df[features], train_df["Sales"])
    test_df["forecast"] = np.maximum(0, np.round(model.predict(test_df[features])))

    return test_df, model.feature_importances_, features

test_df, importances, features = train_store_model(df_all, selected_store)

# 4. MÉTRICAS Y OPTIMIZACIÓN DE INVENTARIO
mape = mean_absolute_percentage_error(test_df["Sales"], test_df["forecast"]) * 100
rmse = np.sqrt(mean_squared_error(test_df["Sales"], test_df["forecast"]))
avg_daily_demand = test_df["forecast"].mean()
demand_std = (test_df["Sales"] - test_df["forecast"]).std()
safety_stock = int(np.ceil(z * demand_std * np.sqrt(lead_time)))
reorder_point = int(np.ceil((avg_daily_demand * lead_time) + safety_stock))

col1, col2, col3, col4 = st.columns(4)
col1.metric("Forecast MAPE", f"{mape:.1f}%")
col2.metric("Forecast RMSE", f"{rmse:,.0f} €")
col3.metric("Safety Stock", f"{safety_stock:,} €")
col4.metric("Reorder Point (ROP)", f"{reorder_point:,} €")

# 5. GRÁFICA INTERACTIVA
fig = go.Figure()
fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["Sales"], mode="lines+markers", name="Actual Sales", line=dict(color="#38bdf8")))
fig.add_trace(go.Scatter(x=test_df["Date"], y=test_df["forecast"], mode="lines", name="XGBoost Forecast", line=dict(color="#f59e0b", dash="dash")))
fig.update_layout(
    title=f"60-Day Actual vs. Forecasted Sales — Store #{selected_store}",
    xaxis_title="Date",
    yaxis_title="Daily Sales",
    template="plotly_dark",
    height=430,
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("View Feature Importance & ETL Summary"):
    imp_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=False)
    st.bar_chart(imp_df.set_index("Feature"))
    st.markdown(
        f"- **Rows processed (open days, sales > 0):** `{len(df_all):,}`\n"
        f"- **Safety Stock Formula:** $Z \\times \\sigma_{{error}} \\times \\sqrt{{Lead\\ Time}} = "
        f"{z} \\times {demand_std:,.1f} \\times \\sqrt{{{lead_time}}} = {safety_stock:,}$\n"
        f"- **Reorder Point (ROP):** $(Avg\\ Daily\\ Forecast \\times Lead\\ Time) + Safety\\ Stock = {reorder_point:,}$"
    )

st.markdown("---")
st.subheader("Project Overview & Data Dictionary")

st.markdown(
    "This application demonstrates an end-to-end **retail demand forecasting pipeline** built with "
    "real historical data from **Rossmann** (European drugstore chain). It combines automated **ETL** "
    "in Pandas, time-series feature engineering, and **XGBoost** regression to translate daily sales "
    "forecasts into actionable inventory policies (**Safety Stock** and **Reorder Point**)."
)

with st.expander("View Model Variables & Definitions"):
    st.markdown(
        """
| Variable | Type | Description |
| :--- | :--- | :--- |
| **`Sales`** | Target | Daily turnover in Euros (€) for open store days (`Open == 1`, `Sales > 0`). |
| **`Promo`** | Binary | Indicates whether the store is running a daily promotion (`1`) or not (`0`). |
| **`dayofweek` / `month` / `year`** | Calendar | Extracted from `Date` to capture weekly and annual seasonality. |
| **`SchoolHoliday`** | Binary | Indicates if the store was affected by public school closures. |
| **`is_state_holiday`** | Binary | Normalized flag derived from `StateHoliday` (`a`, `b`, `c` → `1`; `0` → `0`). |
| **`lag_7` / `lag_14`** | Time-Series | Exact sales from 7 and 14 days prior to capture weekly demand patterns. |
| **`rolling_mean_7` / `rolling_std_7`** | Time-Series | 7-day rolling mean and standard deviation shifted by 1 day to prevent *data leakage*. |
        """
    )

col_btn1, col_btn2, _ = st.columns([1.2, 1.2, 2.6])
with col_btn1:
    st.link_button(
        "Dataset on Kaggle →",
        "https://www.kaggle.com/competitions/rossmann-store-sales/data",
        use_container_width=True,
    )
with col_btn2:
    st.link_button(
        "Source Code on GitHub →",
        "https://github.com/YORSH16/retail-demand-forecasting",
        use_container_width=True,
    )

