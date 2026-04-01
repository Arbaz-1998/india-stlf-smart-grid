"""
STLF Prediction Dashboard — Streamlit Demo
Machine Learning Based Short-Term Load Prediction for Smart Grids in Urban India

Run with:  streamlit run stlf_demo_app.py
Requires:  pip install streamlit joblib pandas numpy matplotlib plotly scikit-learn xgboost
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "STLF — Smart Grid Prediction",
    page_icon   = "⚡",
    layout      = "wide",
    initial_sidebar_state = "expanded"
)

# ── Paths ─────────────────────────────────────────────────────────────────────
import os
OUTPUTS_DIR = r"{OUTPUTS_DIR}"
MODELS_DIR  = os.path.join(OUTPUTS_DIR, "models")
CSV_DIR     = os.path.join(OUTPUTS_DIR, "csv")

DSM_RATE_DEFAULT = 0.50

MICRO_STATES = [
    "ANDAMAN & NICOBAR ISLANDS", "DELHI", "LADAKH", "LAKSHADWEEP",
    "MANIPUR", "MEGHALAYA", "MIZORAM", "NAGALAND", "PUDUCHERRY"
]

COLOURS = {
    "Linear Regression": "#95a5a6",
    "Ridge Regression" : "#3498db",
    "Random Forest"    : "#2ecc71",
    "XGBoost"          : "#e74c3c",
    "Actual"           : "#2c3e50",
    "Programme"        : "#f39c12",
}

# ── Caching ───────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models…")
def load_models():
    model_files = {
        "Linear Regression": "linear_regression_pipeline.pkl",
        "Ridge Regression" : "ridge_regression_pipeline.pkl",
        "Random Forest"    : "random_forest_pipeline.pkl",
        "XGBoost"          : "xgboost_pipeline.pkl",
    }
    loaded = {}
    for name, fname in model_files.items():
        path = os.path.join(MODELS_DIR, fname)
        if os.path.exists(path):
            loaded[name] = joblib.load(path)
    return loaded

@st.cache_data(show_spinner="Loading data…")
def load_data():
    test_path = os.path.join(CSV_DIR, "12_test_set.csv")
    df = pd.read_csv(test_path, parse_dates=["date"])
    return df

# ── App header ────────────────────────────────────────────────────────────────
st.markdown("""
<div style='background: linear-gradient(135deg, #1F4E79 0%, #2E75B6 100%);
            padding: 1.4rem 2rem; border-radius: 10px; margin-bottom: 1.2rem;'>
  <h2 style='color:white; margin:0; font-size:1.5rem;'>
    ⚡ Smart Grid Load Forecasting Dashboard
  </h2>
  <p style='color:#D6E4F0; margin:0.3rem 0 0 0; font-size:0.9rem;'>
    Machine Learning Based Short-Term Load Prediction for Smart Grids in Urban India<br>
    <i>Arbazbeg N Mirza</i>
  </p>
</div>
""", unsafe_allow_html=True)

# ── Load data and models ──────────────────────────────────────────────────────
models  = load_models()
df_test = load_data()

if not models:
    st.error(f"❌ No model files found in `{MODELS_DIR}`. "
             "Please check your outputs/models/ folder.")
    st.stop()

TARGET_COL   = "total_gen_actual"
FEATURE_COLS = [c for c in df_test.columns if c not in [TARGET_COL, "date"]]
all_states   = sorted(df_test["state"].unique().tolist())
non_micro    = [s for s in all_states if s not in MICRO_STATES]

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("### ⚡ Navigation")
page = st.sidebar.radio("", [
    "🏠  Overview",
    "🔮  Single Prediction",
    "📈  Rolling Forecast",
    "🗺️  All States Snapshot",
    "💰  DSM Savings Simulator",
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Models Loaded**")
for name in models:
    st.sidebar.success(f"✓ {name}")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Test Period**  \n"
    f"{df_test['date'].min().date()} → {df_test['date'].max().date()}"
)

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("### 📊 Study Summary — Key Results")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("XGBoost MAPE",   "4.93%",     "✓ Below 5% CERC target")
    c2.metric("States Covered", "33",         "All Indian states + UTs")
    c3.metric("DSM Savings",    "₹7,304 Cr", "76.3% deviation reduction")
    c4.metric("Training Rows",  "35,653",     "State × day observations")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Model Performance Comparison")
        perf_data = {
            "Model"    : ["Linear Regression", "Ridge Regression", "Random Forest", "XGBoost"],
            "MAPE (%)" : [10.10, 9.96, 6.39, 4.93],
            "RMSE (MU)": [16.76, 16.54, 18.64, 15.26],
            "R²"       : [0.9962, 0.9963, 0.9952, 0.9968],
        }
        df_perf    = pd.DataFrame(perf_data)
        bar_colors = [COLOURS.get(m, "#bdc3c7") for m in df_perf["Model"].tolist()]
        fig_perf   = go.Figure()
        fig_perf.add_trace(go.Bar(
            x=df_perf["Model"].tolist(),
            y=df_perf["MAPE (%)"].tolist(),
            marker_color=bar_colors,
            text=df_perf["MAPE (%)"].tolist(),
            texttemplate="%{text:.2f}%",
            textposition="outside"
        ))
        fig_perf.add_hline(y=5, line_dash="dot", line_color="black",
                           annotation_text="5% CERC target")
        fig_perf.update_layout(
            title="Test MAPE by Model", yaxis_title="MAPE (%)",
            height=350, showlegend=False,
            plot_bgcolor="white", yaxis=dict(gridcolor="#eee")
        )
        st.plotly_chart(fig_perf, width="stretch")

    with col2:
        st.markdown("#### Top 10 Feature Importances (SHAP)")
        shap_data = {
            "Feature"    : ["lag_1d_actual", "roll_7d_mean", "roll_14d_mean",
                             "total_monitored_mw", "roll_7d_max", "outage_ratio",
                             "lag_14d_program", "roll_30d_mean", "day_of_week",
                             "lag_7d_program"],
            "Mean |SHAP|": [172.7, 18.8, 13.5, 9.1, 5.8, 5.3, 4.4, 4.0, 2.4, 1.9],
        }
        df_shap     = pd.DataFrame(shap_data).sort_values("Mean |SHAP|")
        shap_colors = [
            "#e74c3c" if f == "lag_1d_actual" else "#3498db"
            for f in df_shap["Feature"].tolist()
        ]
        fig_shap = go.Figure(go.Bar(
            x=df_shap["Mean |SHAP|"].tolist(),
            y=df_shap["Feature"].tolist(),
            orientation="h",
            marker_color=shap_colors,
            text=df_shap["Mean |SHAP|"].tolist(),
            texttemplate="%{text:.1f}",
            textposition="outside"
        ))
        fig_shap.update_layout(
            title="SHAP Feature Importance (XGBoost)",
            xaxis_title="Mean |SHAP value| (MU)",
            height=350, showlegend=False,
            plot_bgcolor="white", xaxis=dict(gridcolor="#eee")
        )
        st.plotly_chart(fig_shap, width="stretch")

    st.markdown("#### State-wise XGBoost MAPE")
    state_mape = {
        "State": ["CHHATISGARH","MAHARASHTRA","WEST BENGAL","ODISHA","MADHYA PRADESH",
                  "RAJASTHAN","TAMIL NADU","UTTAR PRADESH","ANDHRA PRADESH","BIHAR",
                  "JHARKHAND","KARNATAKA","ASSAM","TELANGANA","UTTARAKHAND",
                  "PUNJAB","GUJARAT","KERALA","HIMACHAL PRADESH","ARUNACHAL PRADESH",
                  "HARYANA","SIKKIM","JAMMU AND KASHMIR"],
        "MAPE" : [2.36,2.45,2.57,2.99,3.21,3.29,3.32,3.53,3.60,3.98,
                  4.23,4.65,5.08,5.03,5.19,5.71,6.20,6.37,7.14,7.15,
                  7.83,8.44,10.85],
    }
    df_sm  = pd.DataFrame(state_mape)
    fig_sm = px.bar(
        df_sm, x="State", y="MAPE",
        color="MAPE",
        color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
        text="MAPE"
    )
    fig_sm.add_hline(y=5, line_dash="dot", line_color="black",
                     annotation_text="5% target")
    fig_sm.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_sm.update_layout(
        height=380, xaxis_tickangle=-40,
        coloraxis_showscale=False,
        plot_bgcolor="white",
        yaxis=dict(gridcolor="#eee"),
        yaxis_title="MAPE (%)"
    )
    st.plotly_chart(fig_sm, width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SINGLE PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
elif "Single Prediction" in page:
    st.markdown("### 🔮 Single Day Prediction")
    st.markdown("Select a state and date from the test period to see predictions from all four models.")

    col1, col2 = st.columns(2)
    with col1:
        sel_state = st.selectbox("Select State", non_micro)
    with col2:
        state_dates = df_test[df_test["state"] == sel_state]["date"].sort_values()
        sel_date    = st.date_input(
            "Select Date",
            value=state_dates.iloc[len(state_dates) // 2].date(),
            min_value=state_dates.min().date(),
            max_value=state_dates.max().date()
        )

    row = df_test[
        (df_test["state"] == sel_state) &
        (df_test["date"]  == pd.Timestamp(sel_date))
    ]

    if row.empty:
        st.warning(f"No data available for {sel_state} on {sel_date}.")
    else:
        actual_gen = float(row[TARGET_COL].values[0])
        programme  = float(row["total_gen_program"].values[0])
        X_input    = row[FEATURE_COLS]

        preds = {name: float(model.predict(X_input)[0]) for name, model in models.items()}

        st.markdown("---")
        cols = st.columns(len(preds) + 2)
        cols[0].metric("🎯 Actual Generation",    f"{actual_gen:.1f} MU", "Ground truth")
        cols[1].metric("📋 Programme (Schedule)", f"{programme:.1f} MU",
                       f"{abs(programme - actual_gen) / actual_gen * 100:.1f}% error")
        for i, (name, pred) in enumerate(preds.items()):
            mape = abs(pred - actual_gen) / actual_gen * 100
            cols[i + 2].metric(
                f"{'★ ' if name == 'XGBoost' else ''}{name}",
                f"{pred:.1f} MU",
                f"{mape:.1f}% error"
            )

        st.markdown("---")
        col_l, col_r = st.columns(2)

        with col_l:
            all_labels = ["Actual", "Programme"] + list(preds.keys())
            all_values = [actual_gen, programme] + list(preds.values())
            all_colors = [COLOURS.get(l, "#bdc3c7") for l in all_labels]
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=all_labels, y=all_values,
                marker_color=all_colors,
                text=[f"{v:.1f}" for v in all_values],
                textposition="outside"
            ))
            fig.update_layout(
                title=f"{sel_state} — {sel_date}<br>Generation Forecast (MU)",
                yaxis_title="Generation (MU)",
                height=400, showlegend=False,
                plot_bgcolor="white", yaxis=dict(gridcolor="#eee")
            )
            st.plotly_chart(fig, width="stretch")

        with col_r:
            mape_labels = ["Programme"] + list(preds.keys())
            mape_values = (
                [abs(programme - actual_gen) / actual_gen * 100] +
                [abs(p - actual_gen) / actual_gen * 100 for p in preds.values()]
            )
            mape_colors = [COLOURS.get(l, "#bdc3c7") for l in mape_labels]
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=mape_labels, y=mape_values,
                marker_color=mape_colors,
                text=[f"{v:.1f}%" for v in mape_values],
                textposition="outside"
            ))
            fig2.add_hline(y=5, line_dash="dot", line_color="black",
                           annotation_text="5% CERC target")
            fig2.update_layout(
                title=f"{sel_state} — {sel_date}<br>Absolute Error (%)",
                yaxis_title="Error (%)",
                height=400, showlegend=False,
                plot_bgcolor="white", yaxis=dict(gridcolor="#eee")
            )
            st.plotly_chart(fig2, width="stretch")

        xgb_dev   = abs(preds["XGBoost"] - actual_gen)
        prog_dev  = abs(programme - actual_gen)
        saving_cr = (prog_dev - xgb_dev) * 1e6 * DSM_RATE_DEFAULT / 1e7
        st.info(
            f"**DSM Impact (this day):** Programme deviation = {prog_dev:.1f} MU  |  "
            f"XGBoost deviation = {xgb_dev:.1f} MU  |  "
            f"Estimated saving = ₹{saving_cr:.4f} Crore"
        )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 3 — ROLLING FORECAST
# ═════════════════════════════════════════════════════════════════════════════
elif "Rolling Forecast" in page:
    st.markdown("### 📈 Rolling Forecast — State View")

    col1, col2 = st.columns(2)
    with col1:
        sel_state = st.selectbox("Select State", non_micro, index=1)
    with col2:
        n_days = st.slider("Number of days to show", 14, 90, 30)

    show_models = st.multiselect(
        "Models to display",
        options=list(models.keys()),
        default=["XGBoost", "Random Forest"]
    )

    state_df = (
        df_test[df_test["state"] == sel_state]
        .sort_values("date").head(n_days)
        .reset_index(drop=True)
    )

    if state_df.empty:
        st.warning("No data available.")
    else:
        X_roll    = state_df[FEATURE_COLS]
        actuals   = state_df[TARGET_COL].to_numpy(dtype=float)
        programme = state_df["total_gen_program"].to_numpy(dtype=float)
        dates     = state_df["date"]

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.65, 0.35],
            subplot_titles=["Generation (MU)", "Daily Error (%)"]
        )

        fig.add_trace(go.Scatter(
            x=dates, y=actuals, name="Actual",
            line=dict(color=COLOURS["Actual"], width=2.5)
        ), row=1, col=1)

        fig.add_trace(go.Scatter(
            x=dates, y=programme, name="Programme",
            line=dict(color=COLOURS["Programme"], width=1.5, dash="dot")
        ), row=1, col=1)

        for name in show_models:
            if name in models:
                preds = models[name].predict(X_roll).astype(float)
                fig.add_trace(go.Scatter(
                    x=dates, y=preds, name=name,
                    line=dict(color=COLOURS.get(name, "#999"), width=2, dash="dash")
                ), row=1, col=1)
                err = np.abs(preds - actuals) / actuals * 100
                fig.add_trace(go.Scatter(
                    x=dates, y=err, name=f"{name} err%",
                    line=dict(color=COLOURS.get(name, "#999"), width=1.5),
                    showlegend=False
                ), row=2, col=1)

        prog_err = np.abs(programme - actuals) / actuals * 100
        fig.add_trace(go.Bar(
            x=dates, y=prog_err, name="Programme err%",
            marker_color=COLOURS["Programme"], opacity=0.4, showlegend=False
        ), row=2, col=1)

        fig.add_shape(
            type="line", x0=0, x1=1, xref="paper",
            y0=5, y1=5, yref="y2",
            line=dict(color="black", dash="dot", width=1.2)
        )
        fig.add_annotation(
            x=1, y=5, xref="paper", yref="y2",
            text="5% target", showarrow=False,
            font=dict(size=10), xanchor="right"
        )

        fig.update_layout(
            title=f"{sel_state} — {n_days}-Day Rolling Forecast",
            height=550, hovermode="x unified",
            plot_bgcolor="white", paper_bgcolor="white",
            legend=dict(orientation="h", y=1.08)
        )
        fig.update_yaxes(gridcolor="#eee")
        st.plotly_chart(fig, width="stretch")

        st.markdown("#### Performance Summary")
        summary_rows = []
        for name in models:
            preds = models[name].predict(X_roll).astype(float)
            summary_rows.append({
                "Model"    : name,
                "MAPE (%)" : f"{np.mean(np.abs(preds - actuals) / actuals) * 100:.2f}%",
                "MAE (MU)" : f"{np.mean(np.abs(preds - actuals)):.2f}",
                "Max Err"  : f"{np.max(np.abs(preds - actuals)):.2f} MU",
            })
        summary_rows.append({
            "Model"    : "Programme (baseline)",
            "MAPE (%)" : f"{np.mean(np.abs(programme - actuals) / actuals) * 100:.2f}%",
            "MAE (MU)" : f"{np.mean(np.abs(programme - actuals)):.2f}",
            "Max Err"  : f"{np.max(np.abs(programme - actuals)):.2f} MU",
        })
        st.dataframe(
            pd.DataFrame(summary_rows).set_index("Model"),
            width="stretch"
        )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ALL STATES SNAPSHOT
# ═════════════════════════════════════════════════════════════════════════════
elif "All States Snapshot" in page:
    st.markdown("### 🗺️ All States — Single Day Snapshot")

    available_dates = sorted(df_test["date"].unique())
    mid_date = available_dates[len(available_dates) // 2]
    sel_date = st.date_input(
        "Select Date",
        value=pd.Timestamp(mid_date).date(),
        min_value=pd.Timestamp(available_dates[0]).date(),
        max_value=pd.Timestamp(available_dates[-1]).date()
    )

    snap = df_test[
        (df_test["date"]  == pd.Timestamp(sel_date)) &
        (~df_test["state"].isin(MICRO_STATES))
    ].copy().sort_values("state").reset_index(drop=True)

    if snap.empty:
        st.warning("No data for selected date.")
    else:
        snap["xgb_pred"] = models["XGBoost"].predict(snap[FEATURE_COLS]).astype(float)

        actual_np = snap[TARGET_COL].to_numpy(dtype=float)
        xgb_np    = snap["xgb_pred"].to_numpy(dtype=float)
        prog_np   = snap["total_gen_program"].to_numpy(dtype=float)

        snap["xgb_mape"]  = np.abs(xgb_np  - actual_np) / actual_np * 100
        snap["prog_mape"] = np.abs(prog_np  - actual_np) / actual_np * 100

        col1, col2, col3 = st.columns(3)
        col1.metric("States analysed",    str(len(snap)))
        col2.metric("Avg XGBoost MAPE",   f"{float(snap['xgb_mape'].mean()):.2f}%")
        col3.metric("Avg Programme MAPE", f"{float(snap['prog_mape'].mean()):.2f}%")

        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="Programme Error %",
            x=snap["state"].str.title().str[:12].tolist(),
            y=snap["prog_mape"].tolist(),
            marker_color=COLOURS["Programme"], opacity=0.75
        ))
        fig.add_trace(go.Bar(
            name="XGBoost Error %",
            x=snap["state"].str.title().str[:12].tolist(),
            y=snap["xgb_mape"].tolist(),
            marker_color=COLOURS["XGBoost"], opacity=0.85
        ))
        fig.add_hline(y=5, line_dash="dot", line_color="black",
                      annotation_text="5% CERC target")
        fig.update_layout(
            barmode="group",
            title=f"XGBoost vs Programme Error — All States ({sel_date})",
            yaxis_title="Absolute Error (%)",
            height=430, plot_bgcolor="white",
            yaxis=dict(gridcolor="#eee"),
            legend=dict(orientation="h", y=1.05),
            xaxis_tickangle=-40
        )
        st.plotly_chart(fig, width="stretch")

        fig2 = px.scatter(
            snap, x=TARGET_COL, y="xgb_pred",
            hover_name="state",
            size=np.clip(actual_np, 10, None).tolist(),
            color="xgb_mape",
            color_continuous_scale=["#2ecc71", "#f39c12", "#e74c3c"],
            labels={
                TARGET_COL : "Actual (MU)",
                "xgb_pred" : "XGBoost Pred (MU)",
                "xgb_mape" : "MAPE (%)"
            },
            title=f"Actual vs XGBoost Predicted ({sel_date})"
        )
        mx = float(max(actual_np.max(), xgb_np.max())) * 1.05
        fig2.add_trace(go.Scatter(
            x=[0, mx], y=[0, mx], mode="lines",
            line=dict(color="black", dash="dash", width=1),
            showlegend=False, name="Perfect fit"
        ))
        fig2.update_layout(height=420, plot_bgcolor="white")
        st.plotly_chart(fig2, width="stretch")

# ═════════════════════════════════════════════════════════════════════════════
# PAGE 5 — DSM SAVINGS SIMULATOR
# ═════════════════════════════════════════════════════════════════════════════
elif "DSM Savings" in page:
    st.markdown("### 💰 DSM Penalty Savings Simulator")
    st.markdown(
        "Simulate the financial impact of replacing current day-ahead scheduling "
        "with XGBoost forecasts, under CERC 2024 DSM penalty norms."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        sim_state = st.selectbox("Select State", ["ALL STATES"] + non_micro)
    with col2:
        dsm_rate = st.slider(
            "DSM Rate (₹/kWh)",
            min_value=0.25, max_value=1.50,
            value=0.50, step=0.25,
            help="CERC 2024: ₹0.25–₹1.50/kWh. Conservative proxy = ₹0.50"
        )
    with col3:
        st.markdown("**CERC 2024 Rate Guide**")
        st.markdown("- ₹0.25 — Low deviation  \n- ₹0.50 — Conservative proxy  \n- ₹1.50 — Peak deviation")

    if sim_state == "ALL STATES":
        sim_df = df_test[~df_test["state"].isin(MICRO_STATES)].copy()
    else:
        sim_df = df_test[df_test["state"] == sim_state].copy()

    sim_df = sim_df.sort_values(["state", "date"]).reset_index(drop=True)
    sim_df["xgb_pred"] = models["XGBoost"].predict(sim_df[FEATURE_COLS]).astype(float)

    actual_np = sim_df[TARGET_COL].to_numpy(dtype=float)
    prog_np   = sim_df["total_gen_program"].to_numpy(dtype=float)
    xgb_np    = sim_df["xgb_pred"].to_numpy(dtype=float)

    sim_df["prog_dev"] = np.abs(prog_np - actual_np)
    sim_df["xgb_dev"]  = np.abs(xgb_np  - actual_np)

    total_prog = float(sim_df["prog_dev"].sum())
    total_xgb  = float(sim_df["xgb_dev"].sum())
    reduction  = (1 - total_xgb / total_prog) * 100
    saving_cr  = (total_prog - total_xgb) * 1e6 * dsm_rate / 1e7

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Deviation",   f"{total_prog:,.0f} MU")
    c2.metric("XGBoost Deviation",   f"{total_xgb:,.0f} MU",  f"-{reduction:.1f}%")
    c3.metric("Deviation Reduction", f"{reduction:.1f}%")
    c4.metric("Est. DSM Savings",    f"₹{saving_cr:,.0f} Crore", f"@ ₹{dsm_rate}/kWh")

    daily = (
        sim_df.groupby("date")[["prog_dev", "xgb_dev"]]
        .sum()
        .reset_index()
    )
    daily["cum_prog"] = daily["prog_dev"].cumsum()
    daily["cum_xgb"]  = daily["xgb_dev"].cumsum()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily["date"].tolist(),
        y=daily["cum_prog"].tolist(),
        name="Cumulative — Programme",
        line=dict(color=COLOURS["Programme"], width=2.5),
        fill=None
    ))
    fig.add_trace(go.Scatter(
        x=daily["date"].tolist(),
        y=daily["cum_xgb"].tolist(),
        name="Cumulative — XGBoost",
        line=dict(color=COLOURS["XGBoost"], width=2.5),
        fill="tonexty",
        fillcolor="rgba(46,204,113,0.12)"
    ))
    fig.update_layout(
        title=f"Cumulative Scheduling Deviation — {sim_state}",
        yaxis_title="Cumulative Deviation (MU)",
        height=380, plot_bgcolor="white",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.05),
        yaxis=dict(gridcolor="#eee")
    )
    st.plotly_chart(fig, width="stretch")

    prog_dev_np     = daily["prog_dev"].to_numpy(dtype=float)
    xgb_dev_np      = daily["xgb_dev"].to_numpy(dtype=float)
    daily_saving    = prog_dev_np - xgb_dev_np
    daily_saving_cr = daily_saving * 1e6 * dsm_rate / 1e7
    bar_colors_dsm  = ["#2ecc71" if v >= 0 else "#e74c3c" for v in daily_saving_cr.tolist()]

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=daily["date"].tolist(),
        y=daily_saving_cr.tolist(),
        name="Daily DSM Saving (₹ Cr)",
        marker_color=bar_colors_dsm,
    ))
    fig2.update_layout(
        title=f"Daily DSM Saving Estimate — {sim_state} (@₹{dsm_rate}/kWh)",
        yaxis_title="Saving (₹ Crore)",
        height=300, plot_bgcolor="white",
        yaxis=dict(gridcolor="#eee")
    )
    st.plotly_chart(fig2, width="stretch")

    st.caption(
        f"Note: Savings estimated using a flat proxy rate of ₹{dsm_rate}/kWh. "
        "The actual CERC 2024 rate is frequency-linked (₹0.25–₹1.50/kWh). "
        "Negative daily values indicate days where XGBoost was slightly less "
        "accurate than the programme."
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data: Central Electricity Authority via NITI Aayog NDAP (Datasets 7685, 7672) | "
    "Models: XGBoost, Random Forest, Ridge Regression, Linear Regression | "
    "PDPU School of Petroleum Management © 2026"
)