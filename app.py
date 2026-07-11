import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Page config ----------
st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide")

# ---------- Load data (cached so it doesn't reload on every click) ----------
@st.cache_data
def load_data():
    full_sales = pd.read_csv('dashboard_data/full_sales_data.csv', parse_dates=['Order Date', 'Ship Date'])
    segment_forecasts = pd.read_csv('dashboard_data/segment_forecasts.csv', parse_dates=['ds'])
    overall_forecast = pd.read_csv('dashboard_data/overall_forecast.csv', parse_dates=['ds'])
    model_metrics = pd.read_csv('dashboard_data/model_metrics.csv')
    anomaly_data = pd.read_csv('dashboard_data/anomaly_data.csv', parse_dates=['Order Date'])
    cluster_data = pd.read_csv('dashboard_data/cluster_data.csv')
    return full_sales, segment_forecasts, overall_forecast, model_metrics, anomaly_data, cluster_data

full_sales, segment_forecasts, overall_forecast, model_metrics, anomaly_data, cluster_data = load_data()

# ---------- Sidebar navigation ----------
st.sidebar.title("Sales Forecasting System")
page = st.sidebar.radio(
    "Go to page:",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"]
)

# ============================================================
# PAGE 1 — Sales Overview Dashboard
# ============================================================
if page == "Sales Overview":
    st.title("📊 Sales Overview Dashboard")

    # --- Total sales by year (bar chart) ---
    st.subheader("Total Sales by Year")
    yearly = full_sales.groupby(full_sales['Order Date'].dt.year)['Sales'].sum()
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ax1.bar(yearly.index.astype(str), yearly.values, color='steelblue')
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Total Sales ($)")
    st.pyplot(fig1)

    # --- Monthly sales trend line chart ---
    st.subheader("Monthly Sales Trend")
    monthly = full_sales.groupby(pd.Grouper(key='Order Date', freq='ME'))['Sales'].sum()
    fig2, ax2 = plt.subplots(figsize=(10, 4))
    ax2.plot(monthly.index, monthly.values, marker='o', color='darkorange')
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Total Sales ($)")
    st.pyplot(fig2)

    # --- Sales by region and category (interactive filters) ---
    st.subheader("Sales by Region & Category")
    col1, col2 = st.columns(2)
    with col1:
        region_filter = st.multiselect(
            "Filter by Region", options=full_sales['Region'].unique(),
            default=list(full_sales['Region'].unique())
        )
    with col2:
        category_filter = st.multiselect(
            "Filter by Category", options=full_sales['Category'].unique(),
            default=list(full_sales['Category'].unique())
        )

    filtered = full_sales[
        full_sales['Region'].isin(region_filter) & full_sales['Category'].isin(category_filter)
    ]
    pivot = filtered.groupby(['Region', 'Category'])['Sales'].sum().unstack(fill_value=0)
    st.bar_chart(pivot)

# ============================================================
# PAGE 2 — Forecast Explorer
# ============================================================
elif page == "Forecast Explorer":
    st.title("🔮 Forecast Explorer")

    segment_options = segment_forecasts['Segment'].unique().tolist()
    selected_segment = st.selectbox("Select Category or Region:", segment_options)

    horizon = st.slider("Forecast horizon (months ahead):", min_value=1, max_value=3, value=3)

    seg_data = segment_forecasts[segment_forecasts['Segment'] == selected_segment].head(horizon)

    st.subheader(f"Forecast for: {selected_segment}")
    fig3, ax3 = plt.subplots(figsize=(9, 4))
    ax3.plot(seg_data['ds'], seg_data['yhat'], marker='o', color='green', label='Forecast')
    ax3.fill_between(seg_data['ds'], seg_data['yhat_lower'], seg_data['yhat_upper'],
                      color='green', alpha=0.2, label='Confidence Interval')
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Forecasted Sales ($)")
    ax3.legend()
    st.pyplot(fig3)

    st.dataframe(seg_data[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
        columns={'ds': 'Date', 'yhat': 'Forecast', 'yhat_lower': 'Lower Bound', 'yhat_upper': 'Upper Bound'}
    ))

    # --- MAE / RMSE of the best model ---
    st.subheader("Model Performance (Overall Prophet Model)")
    mcol1, mcol2 = st.columns(2)
    mcol1.metric("MAE", f"${model_metrics['MAE'].iloc[0]:,.2f}")
    mcol2.metric("RMSE", f"${model_metrics['RMSE'].iloc[0]:,.2f}")

# ============================================================
# PAGE 3 — Anomaly Report
# ============================================================
elif page == "Anomaly Report":
    st.title("⚠️ Anomaly Report")

    st.subheader("Weekly Sales with Detected Anomalies")
    fig4, ax4 = plt.subplots(figsize=(10, 4))
    ax4.plot(anomaly_data['Order Date'], anomaly_data['Total Sales'], alpha=0.6, label='Weekly Sales')
    anomalies = anomaly_data[anomaly_data['Anomaly_IF'] == -1]
    ax4.scatter(anomalies['Order Date'], anomalies['Total Sales'],
                color='red', marker='X', s=100, label='Anomaly', zorder=5)
    ax4.set_xlabel("Date")
    ax4.set_ylabel("Total Sales ($)")
    ax4.legend()
    st.pyplot(fig4)

    st.subheader("Detected Anomaly Dates")
    st.dataframe(
        anomalies[['Order Date', 'Total Sales']].rename(
            columns={'Order Date': 'Date', 'Total Sales': 'Sales ($)'}
        ).reset_index(drop=True)
    )

# ============================================================
# PAGE 4 — Product Demand Segments
# ============================================================
elif page == "Product Demand Segments":
    st.title("🧩 Product Demand Segments")

    st.subheader("Cluster Visualization (PCA-reduced)")
    fig5, ax5 = plt.subplots(figsize=(8, 6))
    colors_map = {0: 'steelblue', 1: 'red', 2: 'green', 3: 'orange'}
    for cluster_id in sorted(cluster_data['Cluster'].unique()):
        subset = cluster_data[cluster_data['Cluster'] == cluster_id]
        ax5.scatter(subset['PCA1'], subset['PCA2'],
                    color=colors_map.get(cluster_id, 'gray'),
                    label=subset['Cluster_Label'].iloc[0], s=100)
    ax5.set_xlabel("PC1")
    ax5.set_ylabel("PC2")
    ax5.legend()
    st.pyplot(fig5)

    st.subheader("Sub-Categories by Demand Cluster")
    st.dataframe(
        cluster_data[['Cluster_Label', 'Total_Sales', 'Growth_Rate_Pct', 'Volatility', 'Avg_Order_Value']]
        .rename(columns={
            'Cluster_Label': 'Demand Segment',
            'Total_Sales': 'Total Sales ($)',
            'Growth_Rate_Pct': 'Growth Rate (%)',
            'Volatility': 'Volatility',
            'Avg_Order_Value': 'Avg Order Value ($)'
        })
    )
