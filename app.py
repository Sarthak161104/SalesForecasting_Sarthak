"""Sales Forecasting & Demand Intelligence Dashboard.

Reads the pre-computed outputs in artifacts/ (produced by analysis.ipynb) so pages
render instantly — no model is trained at request time.

Run:    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ART = Path(__file__).parent / "artifacts"

st.set_page_config(
    page_title="Demand Intelligence — Superstore",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------------- data
@st.cache_data(show_spinner="Loading analysis artifacts…")
def load_artifacts() -> dict:
    data = {
        "meta": json.loads((ART / "metadata.json").read_text()),
        "sales": pd.read_csv(ART / "sales_enriched.csv", parse_dates=["Order Date", "Ship Date"]),
        "monthly": pd.read_csv(ART / "monthly_sales.csv", parse_dates=["Order Date"], index_col="Order Date"),
        "seg_fc": pd.read_csv(ART / "segment_forecasts.csv", parse_dates=["month"]),
        "seg_metrics": json.loads((ART / "segment_metrics.json").read_text()),
        "weekly": pd.read_csv(ART / "weekly_series.csv", parse_dates=["week"]),
        "anomalies": pd.read_csv(ART / "weekly_anomalies.csv", parse_dates=["week"]),
        "clusters": pd.read_csv(ART / "subcat_clusters.csv"),
        "model_cmp": pd.read_csv(ART / "model_comparison.csv", index_col="Model"),
    }
    return data


missing = [f for f in ("metadata.json", "sales_enriched.csv", "segment_forecasts.csv")
           if not (ART / f).exists()]
if missing:
    st.error(
        "Analysis artifacts are missing: "
        + ", ".join(missing)
        + "\n\nRun the notebook first — `jupyter nbconvert --execute analysis.ipynb` — "
        "then reload this page."
    )
    st.stop()

try:
    D = load_artifacts()
except Exception as exc:  # corrupt/partial artifacts should fail loud but readable
    st.error(f"Could not load artifacts: {exc}")
    st.stop()

META = D["meta"]
BEST = META["best_model"]


def money(x: float) -> str:
    return f"${x:,.0f}"


def money_compact(x: float) -> str:
    """Short form for KPI cards so st.metric never truncates ($2.26M, $459)."""
    if abs(x) >= 1_000_000:
        return f"${x / 1_000_000:.2f}M"
    if abs(x) >= 10_000:
        return f"${x / 1_000:.0f}K"
    return f"${x:,.0f}"


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📦 Demand Intelligence")
    page = st.radio(
        "Navigate",
        ["📊 Sales Overview", "🔮 Forecast Explorer", "🚨 Anomaly Report", "🧩 Demand Segments"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(
        f"Data: {META['data_range'][0]} → {META['data_range'][1]}  \n"
        f"Production model: **{BEST}**  \n"
        f"Artifacts generated {META['generated_on']}"
    )


# ----------------------------------------------------------------------------- page 1
def page_overview() -> None:
    st.header("Sales Overview")
    sales = D["sales"]

    fcol1, fcol2 = st.columns(2)
    regions = fcol1.multiselect("Region", sorted(sales["Region"].unique()))
    categories = fcol2.multiselect("Category", sorted(sales["Category"].unique()))
    view = sales
    if regions:
        view = view[view["Region"].isin(regions)]
    if categories:
        view = view[view["Category"].isin(categories)]
    if view.empty:
        st.warning("No rows match the selected filters — clear a filter to see data.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total revenue", money_compact(view["Sales"].sum()))
    k2.metric("Orders", f"{view['Order ID'].nunique():,}")
    k3.metric("Avg order value", money_compact(view["Sales"].sum() / view["Order ID"].nunique()))
    k4.metric("Avg ship time", f"{view['Shipping Days'].mean():.2f} d")

    c1, c2 = st.columns(2)
    yearly = view.groupby("Year")["Sales"].sum().reset_index()
    c1.plotly_chart(
        px.bar(yearly, x="Year", y="Sales", title="Total sales by year", text_auto=".2s"),
        use_container_width=True,
    )
    trend = (view.set_index("Order Date")["Sales"].resample("ME").sum().reset_index())
    c2.plotly_chart(
        px.line(trend, x="Order Date", y="Sales", title="Monthly sales trend", markers=True),
        use_container_width=True,
    )

    c3, c4 = st.columns(2)
    by_region = view.groupby("Region")["Sales"].sum().sort_values().reset_index()
    c3.plotly_chart(
        px.bar(by_region, x="Sales", y="Region", orientation="h", title="Sales by region"),
        use_container_width=True,
    )
    by_cat = view.groupby(["Category", "Sub-Category"])["Sales"].sum().reset_index()
    c4.plotly_chart(
        px.sunburst(by_cat, path=["Category", "Sub-Category"], values="Sales",
                    title="Sales by category → sub-category"),
        use_container_width=True,
    )


# ----------------------------------------------------------------------------- page 2
def page_forecast() -> None:
    st.header("Forecast Explorer")
    st.caption(f"Forecasts come from the hold-out-winning model (**{BEST}**), retrained on the "
               "full 2015–2018 history. The shaded band is the model's uncertainty interval.")

    seg_fc = D["seg_fc"]
    segment_names = sorted(seg_fc["segment"].unique())
    kind = st.selectbox("Slice by", ["Overall", "Category", "Region"])
    if kind == "Overall":
        segment = "Overall"
    else:
        options = [s.split(": ", 1)[1] for s in segment_names if s.startswith(f"{kind}:")]
        segment = f"{kind}: {st.selectbox(kind, options)}"

    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    fc = seg_fc[seg_fc["segment"] == segment].sort_values("month").head(horizon)
    if fc.empty:
        st.warning(f"No forecast stored for segment “{segment}”.")
        return

    sales = D["sales"]
    if segment == "Overall":
        hist = sales.set_index("Order Date")["Sales"].resample("ME").sum()
    else:
        col, val = segment.split(": ", 1)
        hist = (sales[sales[col] == val].set_index("Order Date")["Sales"].resample("ME").sum())
    hist = hist.iloc[-24:]

    fig = go.Figure()
    fig.add_scatter(x=hist.index, y=hist.values, name="Actual (last 24 months)",
                    mode="lines+markers", line=dict(color="#4C78A8"))
    joint_x = [hist.index[-1], *fc["month"]]
    fig.add_scatter(x=joint_x, y=[hist.values[-1], *fc["yhat"]], name="Forecast",
                    mode="lines+markers", line=dict(color="#E45756", dash="dash"))
    fig.add_scatter(x=list(fc["month"]) + list(fc["month"])[::-1],
                    y=list(fc["hi"]) + list(fc["lo"])[::-1],
                    fill="toself", fillcolor="rgba(228,87,86,0.15)",
                    line=dict(width=0), name="Uncertainty interval", hoverinfo="skip")
    fig.update_layout(title=f"{segment} — {horizon}-month forecast ({BEST})",
                      yaxis_title="Monthly sales ($)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    m = D["seg_metrics"].get(segment, {})
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE (hold-out)", money(m.get("MAE", float("nan"))))
    m2.metric("RMSE (hold-out)", money(m.get("RMSE", float("nan"))))
    m3.metric("MAPE (hold-out)", f"{m.get('MAPE %', float('nan')):.1f}%")
    st.caption("Errors measured on the untouched Oct–Dec 2018 hold-out window for this segment.")

    show = fc.assign(month=fc["month"].dt.strftime("%B %Y")).rename(
        columns={"month": "Month", "yhat": "Forecast", "lo": "Low (95%)", "hi": "High (95%)"})
    st.dataframe(show[["Month", "Forecast", "Low (95%)", "High (95%)"]].round(0),
                 use_container_width=True, hide_index=True)

    with st.expander("How the three candidate models compared"):
        st.dataframe(D["model_cmp"], use_container_width=True)


# ----------------------------------------------------------------------------- page 3
def page_anomalies() -> None:
    st.header("Anomaly Report")
    weekly, anoms = D["weekly"], D["anomalies"]

    method = st.radio("Detector", ["Both methods agree", "Isolation Forest", "Z-score"],
                      horizontal=True)
    if method == "Both methods agree":
        hits = anoms[anoms["methods"] == "both"]
    elif method == "Isolation Forest":
        hits = anoms[anoms["methods"].isin(["both", "isolation_forest"])]
    else:
        hits = anoms[anoms["methods"].isin(["both", "zscore"])]

    fig = go.Figure()
    fig.add_scatter(x=weekly["week"], y=weekly["sales"], mode="lines",
                    name="Weekly sales", line=dict(color="#4C78A8", width=1.2))
    fig.add_scatter(x=hits["week"], y=hits["sales"], mode="markers", name="Anomalies",
                    marker=dict(color="#E45756", size=10, symbol="diamond"))
    fig.update_layout(title=f"Weekly sales with anomalies — {method} ({len(hits)} weeks)",
                      yaxis_title="Sales ($)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    if hits.empty:
        st.info("No anomalies under this detector selection.")
        return

    table = hits.assign(week=hits["week"].dt.date).rename(columns={
        "week": "Week", "sales": "Sales", "roll_mean": "Expected (8-wk mean)",
        "zscore": "Z-score", "direction": "Type", "likely_explanation": "Likely explanation"})
    st.dataframe(table[["Week", "Sales", "Expected (8-wk mean)", "Z-score", "Type",
                        "Likely explanation"]],
                 use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download anomaly table (CSV)",
                       table.to_csv(index=False).encode(), "anomalies.csv", "text/csv")


# ----------------------------------------------------------------------------- page 4
def page_segments() -> None:
    st.header("Product Demand Segments")
    cl = D["clusters"]

    st.caption(f"K-Means grouped the 17 sub-categories into {META['n_clusters']} demand-behaviour "
               "segments using total volume, growth, volatility and average order value. "
               "Bubble size = total revenue.")

    fig = px.scatter(
        cl, x="pca1", y="pca2", color="segment_label", size="total_sales",
        hover_name="sub_category",
        hover_data={"pca1": False, "pca2": False, "total_sales": ":$,.0f",
                    "yoy_growth_%": ":.1f", "volatility": ":.2f"},
        title="Demand-behaviour map (PCA projection)", size_max=45)
    fig.update_layout(legend_title="Segment", xaxis_title="PC1", yaxis_title="PC2")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster membership & stocking strategy")
    tbl = cl.rename(columns={
        "sub_category": "Sub-Category", "segment_label": "Segment",
        "total_sales": "Total sales", "yoy_growth_%": "YoY growth %",
        "volatility": "Volatility (CV)", "avg_order_value": "Avg order value",
        "stocking_strategy": "Recommended stocking strategy"})
    st.dataframe(
        tbl[["Sub-Category", "Segment", "Total sales", "YoY growth %", "Volatility (CV)",
             "Avg order value", "Recommended stocking strategy"]]
        .sort_values(["Segment", "Total sales"], ascending=[True, False]).round(2),
        use_container_width=True, hide_index=True)


PAGES = {
    "📊 Sales Overview": page_overview,
    "🔮 Forecast Explorer": page_forecast,
    "🚨 Anomaly Report": page_anomalies,
    "🧩 Demand Segments": page_segments,
}
PAGES[page]()
