# =============================================================================
#  visualise.py  —  All EDA charts, model result charts, Power BI Excel export
# =============================================================================

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f"]


def _save(fig, path: str, dpi: int = 130):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → {os.path.basename(path)}")


# =============================================================================
#  EDA CHARTS
# =============================================================================

def eda_generation_timeseries(df: pd.DataFrame, group_col: str,
                               actual_col: str, output_dir: str):
    """Daily actual generation per group with 30-day rolling average overlay."""
    groups = sorted(df[group_col].astype(str).unique())[:8]
    fig, axes = plt.subplots(len(groups), 1,
                             figsize=(16, 2.8 * len(groups)), sharex=True)
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle(f"Daily Actual Generation by {group_col.title()}  (Full Dataset)",
                 fontsize=13, fontweight="bold", y=1.01)
    for ax, grp, col in zip(axes, groups, PALETTE):
        sub  = df[df[group_col].astype(str) == grp].sort_values("date")
        roll = sub.set_index("date")[actual_col].rolling(30).mean()
        ax.fill_between(sub["date"], sub[actual_col], alpha=0.22, color=col)
        ax.plot(sub["date"], sub[actual_col], lw=0.55, color=col, alpha=0.75)
        ax.plot(roll.index, roll.values, lw=1.6, color="black",
                alpha=0.6, label="30-day avg")
        ax.set_ylabel("MU", fontsize=8)
        ax.set_title(grp, fontsize=9, loc="left", fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.3)
        ax.legend(fontsize=7, loc="upper left")
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda1_generation_timeseries.png")


def eda_seasonal_monthly(df: pd.DataFrame, group_col: str,
                          actual_col: str, output_dir: str):
    """Average generation by month per group — reveals seasonal peaks."""
    df = df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.month
    monthly = df.groupby([group_col, "month"])[actual_col].mean().reset_index()
    month_labels = ["Jan","Feb","Mar","Apr","May","Jun",
                    "Jul","Aug","Sep","Oct","Nov","Dec"]
    groups = sorted(df[group_col].astype(str).unique())[:8]

    fig, ax = plt.subplots(figsize=(13, 5))
    for grp, col in zip(groups, PALETTE):
        sub = monthly[monthly[group_col].astype(str) == grp].sort_values("month")
        ax.plot(sub["month"], sub[actual_col], marker="o", label=grp,
                color=col, lw=2, ms=6)
        peak = sub.loc[sub[actual_col].idxmax()]
        ax.annotate(f"Peak\n{month_labels[int(peak['month'])-1]}",
                    xy=(peak["month"], peak[actual_col]),
                    xytext=(0, 12), textcoords="offset points",
                    fontsize=6.5, color=col, ha="center",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_labels)
    ax.set_title("Average Daily Generation by Month  (Seasonal Pattern)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Daily Generation (MU)")
    ax.legend(fontsize=8); ax.grid(ls="--", alpha=0.35)
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda2_seasonal_monthly.png")


def eda_dayofweek(df: pd.DataFrame, group_col: str,
                   actual_col: str, output_dir: str):
    """Average generation by day of week — reveals weekend demand dip."""
    df = df.copy()
    df["dow"] = pd.to_datetime(df["date"]).dt.dayofweek
    dow_avg   = df.groupby([group_col, "dow"])[actual_col].mean().reset_index()
    groups    = sorted(df[group_col].astype(str).unique())[:8]
    dow_labels = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    fig, ax = plt.subplots(figsize=(11, 5))
    for grp, col in zip(groups, PALETTE):
        sub = dow_avg[dow_avg[group_col].astype(str) == grp].sort_values("dow")
        ax.plot(sub["dow"], sub[actual_col], marker="s", label=grp,
                color=col, lw=2, ms=7)
    ax.set_xticks(range(7))
    ax.set_xticklabels(dow_labels)
    ax.axvspan(4.5, 6.5, alpha=0.08, color="grey", label="Weekend")
    ax.set_title("Average Generation by Day of Week  (Weekend Effect)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Daily Generation (MU)")
    ax.legend(fontsize=8); ax.grid(ls="--", alpha=0.35)
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda3_dayofweek.png")


def eda_yoy_growth(df: pd.DataFrame, group_col: str,
                    actual_col: str, output_dir: str):
    """Year-on-year growth in mean daily generation."""
    df = df.copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    yearly = (df[df["year"].between(2018, 2025)]
              .groupby([group_col, "year"])[actual_col].mean().reset_index())
    groups = sorted(df[group_col].astype(str).unique())[:8]

    fig, ax = plt.subplots(figsize=(13, 5))
    for grp, col in zip(groups, PALETTE):
        sub = yearly[yearly[group_col].astype(str) == grp].sort_values("year")
        ax.plot(sub["year"], sub[actual_col], marker="o", label=grp,
                color=col, lw=2.2, ms=7)
        if len(sub) >= 2:
            y1, y2 = sub[actual_col].iloc[-2], sub[actual_col].iloc[-1]
            ax.annotate(f"{(y2-y1)/y1*100:+.1f}%",
                        xy=(sub["year"].iloc[-1], y2),
                        xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color=col)
    ax.set_xticks(range(2018, 2026))
    ax.set_title("Year-on-Year Growth in Mean Daily Generation  (2018–2025)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Mean Daily Generation (MU)")
    ax.legend(fontsize=8); ax.grid(ls="--", alpha=0.35)
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda4_yoy_growth.png")


def eda_deviation(df: pd.DataFrame, group_col: str,
                   dev_col: str, output_dir: str):
    """Deviation distribution histogram + notched boxplot per group."""
    groups = sorted(df[group_col].astype(str).unique())[:8]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Generation Deviation Analysis  (Actual − Programme)",
                 fontsize=12, fontweight="bold")

    axes[0].hist(df[dev_col].dropna(), bins=80, color="#e74c3c",
                 edgecolor="white", lw=0.3, alpha=0.85)
    axes[0].axvline(0, color="black", lw=2, ls="--", label="Zero deviation")
    axes[0].axvline(df[dev_col].mean(), color="navy", lw=1.5, ls=":",
                    label=f"Mean = {df[dev_col].mean():.2f} MU")
    axes[0].set_title("Daily Deviation Distribution (MU)")
    axes[0].set_xlabel("Deviation (MU)"); axes[0].set_ylabel("Frequency")
    axes[0].legend(fontsize=8)

    box_data = [df[df[group_col].astype(str) == g][dev_col].dropna()
                for g in groups]
    bp = axes[1].boxplot(box_data, tick_labels=groups, patch_artist=True, notch=True,
                          medianprops=dict(color="black", lw=2))
    for patch, col in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    axes[1].axhline(0, color="black", lw=1.5, ls="--")
    axes[1].set_title("Daily Deviation by Group")
    axes[1].set_ylabel("Deviation (MU)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda5_deviation.png")


def eda_capacity_utilisation(df: pd.DataFrame, group_col: str, output_dir: str):
    """Monthly capacity utilisation heatmap + line chart."""
    df = df.copy()
    df["month"]    = pd.to_datetime(df["date"]).dt.month
    df["cap_util"] = (df["available_cap_mw"] / df["monitored_cap_mw"].replace(0, np.nan)).clip(0, 1)
    month_labels   = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    groups         = sorted(df[group_col].astype(str).unique())[:8]

    pivot = df.pivot_table(values="cap_util", index=group_col, columns="month", aggfunc="mean")
    pivot.columns = month_labels

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle("Capacity Utilisation Analysis", fontsize=12, fontweight="bold")

    for grp, col in zip(groups, PALETTE):
        row = df[df[group_col].astype(str) == grp].groupby("month")["cap_util"].mean()
        axes[0].plot(row.index, row.values * 100, marker="o", label=grp,
                     color=col, lw=2)
    axes[0].set_xticks(range(1, 13))
    axes[0].set_xticklabels(month_labels, rotation=30)
    axes[0].set_title("Monthly Avg Capacity Utilisation (%)")
    axes[0].set_ylabel("Utilisation (%)"); axes[0].legend(fontsize=8)
    axes[0].grid(ls="--", alpha=0.35)

    sns.heatmap(pivot * 100, cmap="RdYlGn", annot=True, fmt=".0f",
                linewidths=0.5, ax=axes[1], vmin=50, vmax=100,
                cbar_kws={"label": "Utilisation (%)"})
    axes[1].set_title("Capacity Utilisation Heatmap (Group × Month)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda6_capacity_utilisation.png")


def eda_programme_vs_actual(df: pd.DataFrame, group_col: str,
                              program_col: str, actual_col: str,
                              output_dir: str):
    """Scatter of Programme vs Actual per group with Pearson r."""
    groups = sorted(df[group_col].astype(str).unique())[:5]
    fig, axes = plt.subplots(1, len(groups), figsize=(4.5 * len(groups), 4))
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle("Programme vs Actual Generation  (Scheduling Accuracy)",
                 fontsize=12, fontweight="bold")
    for ax, grp, col in zip(axes, groups, PALETTE):
        sub  = df[df[group_col].astype(str) == grp].dropna(subset=[program_col, actual_col])
        ax.scatter(sub[program_col], sub[actual_col], alpha=0.15, s=6, color=col)
        lim = [min(sub[program_col].min(), sub[actual_col].min()),
               max(sub[program_col].max(), sub[actual_col].max())]
        ax.plot(lim, lim, "k--", lw=1.2, label="Perfect")
        r = sub[[program_col, actual_col]].corr().iloc[0, 1]
        ax.set_title(f"{grp}\nr = {r:.3f}", fontsize=8, fontweight="bold")
        ax.set_xlabel("Programme (MU)", fontsize=7)
        if ax is axes[0]:
            ax.set_ylabel("Actual (MU)", fontsize=7)
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda7_programme_vs_actual.png")


def eda_seasonal_heatmap(df: pd.DataFrame, actual_col: str, output_dir: str):
    """Day-of-week × Month heatmap of mean generation."""
    df = df.copy()
    df["month"] = pd.to_datetime(df["date"]).dt.month
    df["dow"]   = pd.to_datetime(df["date"]).dt.dayofweek
    pivot = df.pivot_table(values=actual_col, index="dow",
                           columns="month", aggfunc="mean")
    pivot.index   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"]
    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(pivot, cmap="YlOrRd", annot=True, fmt=".0f",
                linewidths=0.4, ax=ax,
                cbar_kws={"label": "Mean Daily Generation (MU)"})
    ax.set_title("Seasonal Heatmap — Day of Week × Month",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda8_seasonal_heatmap.png")


def eda_correlation_matrix(df: pd.DataFrame, feature_cols: list, output_dir: str):
    """Correlation heatmap of numeric features."""
    num_cols = [c for c in feature_cols
                if c not in ("region", "state")
                and df[c].dtype in (np.float32, np.float64, "float32", "float64", int)
                and df[c].nunique() > 5][:22]
    if len(num_cols) < 2:
        return
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", center=0,
                annot=True, fmt=".2f", linewidths=0.4,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Feature Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda9_correlation_matrix.png")


def eda_missing_values(df_station_raw: pd.DataFrame,
                        df_region: pd.DataFrame,
                        output_dir: str):
    """Side-by-side missing value bar charts for both datasets."""
    miss1 = (df_station_raw.isnull().mean() * 100).sort_values(ascending=False)
    miss1 = miss1[miss1 > 0]
    miss2 = (df_region.isnull().mean() * 100).sort_values(ascending=False)
    miss2 = miss2[miss2 > 0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Missing Value Analysis — Both Datasets",
                 fontsize=12, fontweight="bold")

    if not miss1.empty:
        colors = ["#e74c3c" if v > 50 else "#f39c12" if v > 10 else "#27ae60"
                  for v in miss1.values]
        bars = axes[0].barh(range(len(miss1)), miss1.values, color=colors)
        axes[0].set_yticks(range(len(miss1)))
        axes[0].set_yticklabels(miss1.index, fontsize=8)
        axes[0].axvline(10, color="orange", lw=1.5, ls="--", label="10%")
        axes[0].axvline(50, color="red",    lw=1.5, ls="--", label="50%")
        for bar, v in zip(bars, miss1.values):
            axes[0].text(v + 0.5, bar.get_y() + bar.get_height() / 2,
                         f"{v:.1f}%", va="center", fontsize=7)
        axes[0].set_title("Station Dataset (sampled_data)")
        axes[0].set_xlabel("Missing (%)")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(0.5, 0.5, "No missing values ✓",
                     ha="center", va="center", fontsize=14,
                     color="green", transform=axes[0].transAxes)
        axes[0].set_title("Station Dataset")

    if not miss2.empty:
        axes[1].barh(miss2.index, miss2.values, color="#3498db")
        axes[1].set_title("Region Dataset")
        axes[1].set_xlabel("Missing (%)")
    else:
        axes[1].text(0.5, 0.5, "No missing values ✓",
                     ha="center", va="center", fontsize=14,
                     color="green", transform=axes[1].transAxes)
        axes[1].set_title("Region Dataset — No Missing Values")

    plt.tight_layout()
    _save(fig, f"{output_dir}/eda10_missing_values.png")


def eda_deviation_trend(df: pd.DataFrame, group_col: str,
                         dev_pct_col: str, dev_mu_col: str, output_dir: str):
    """Has scheduling accuracy improved year-on-year?"""
    df = df.copy()
    df["year"] = pd.to_datetime(df["date"]).dt.year
    yr_data    = (df[df["year"].between(2018, 2025)]
                  .groupby(["year", group_col])
                  .agg(mean_dev=( dev_pct_col, "mean"),
                       std_dev =(dev_pct_col,  "std"),
                       abs_mu  =(dev_mu_col,   lambda x: x.abs().mean()))
                  .reset_index())
    groups = sorted(df[group_col].astype(str).unique())[:8]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle("Deviation % Trend Over Years  (Scheduling Accuracy)",
                 fontsize=12, fontweight="bold")
    for grp, col in zip(groups, PALETTE):
        sub = yr_data[yr_data[group_col].astype(str) == grp].sort_values("year")
        axes[0].plot(sub["year"], sub["mean_dev"], marker="o",
                     label=grp, color=col, lw=2)
        axes[0].fill_between(sub["year"],
                             sub["mean_dev"] - sub["std_dev"],
                             sub["mean_dev"] + sub["std_dev"],
                             alpha=0.1, color=col)
        axes[1].plot(sub["year"], sub["abs_mu"], marker="s",
                     label=grp, color=col, lw=2)
    for ax in axes:
        ax.set_xlabel("Year"); ax.legend(fontsize=8); ax.grid(ls="--", alpha=0.35)
    axes[0].axhline(0, color="black", lw=1, ls="--")
    axes[0].set_title("Mean Cumulative Deviation % per Year\n(shaded = ±1 std dev)")
    axes[0].set_ylabel("Deviation %")
    axes[1].set_title("Mean |Daily Deviation| per Year (MU)")
    axes[1].set_ylabel("|Deviation| (MU)")
    plt.tight_layout()
    _save(fig, f"{output_dir}/eda11_deviation_trend.png")


# =============================================================================
#  MODEL RESULT CHARTS
# =============================================================================

def plot_model_comparison(test_results: dict, output_dir: str):
    df  = pd.DataFrame(list(test_results.values())).set_index("Model")
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    fig.suptitle("Test Set — Model Comparison", fontsize=13, fontweight="bold")
    for ax, metric in zip(axes, ["MAPE (%)", "RMSE (MU)", "MAE (MU)", "R²"]):
        vals   = df[metric]
        colors = (["#27ae60" if v < 5 else "#e74c3c" for v in vals]
                  if metric == "MAPE (%)" else PALETTE[:len(vals)])
        bars   = ax.barh(vals.index, vals, color=colors,
                         edgecolor="white", height=0.5)
        if metric == "MAPE (%)":
            ax.axvline(5, color="black", lw=1.5, ls="--", label="5% target")
            ax.legend(fontsize=8)
        for bar, v in zip(bars, vals):
            ax.text(v + max(vals) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{v:.3f}", va="center", fontsize=8)
        ax.set_title(metric, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    _save(fig, f"{output_dir}/model1_comparison.png")


def plot_actual_vs_predicted(df_test: pd.DataFrame, predictions: dict,
                              group_col: str, actual_col: str,
                              best_model: str, output_dir: str):
    groups = sorted(df_test[group_col].astype(str).unique())[:4]
    preds  = predictions[best_model]
    fig, axes = plt.subplots(len(groups), 1,
                             figsize=(14, 3.5 * len(groups)), sharex=False)
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle(f"Actual vs Predicted — {best_model}", fontsize=12,
                 fontweight="bold")
    for ax, grp, col in zip(axes, groups, PALETTE):
        mask = df_test[group_col].astype(str) == grp
        ax.plot(df_test["date"].values[mask], df_test[actual_col].values[mask],
                label="Actual", color="#2c3e50", lw=1)
        ax.plot(df_test["date"].values[mask], preds[mask],
                label="Predicted", color=col, lw=1, ls="--", alpha=0.85)
        ax.set_title(grp, fontsize=9, loc="left")
        ax.set_ylabel("Generation (MU)", fontsize=8)
        ax.legend(fontsize=8); ax.grid(ls="--", alpha=0.3)
    plt.tight_layout()
    _save(fig, f"{output_dir}/model2_actual_vs_predicted.png")


def plot_residuals(df_test: pd.DataFrame, predictions: dict,
                   actual_col: str, output_dir: str):
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    fig.suptitle("Residual Distribution by Model", fontsize=12, fontweight="bold")
    for ax, (name, preds), col in zip(axes, predictions.items(), PALETTE):
        errors = df_test[actual_col].values - preds
        ax.hist(errors, bins=60, color=col, edgecolor="white", lw=0.3)
        ax.axvline(0, color="black", lw=1.5, ls="--")
        ax.set_title(name, fontsize=8)
        ax.set_xlabel("Residual (MU)")
        if ax is axes[0]:
            ax.set_ylabel("Frequency")
    plt.tight_layout()
    _save(fig, f"{output_dir}/model3_residuals.png")


def plot_scatter_by_group(df_test: pd.DataFrame, predictions: dict,
                           group_col: str, actual_col: str,
                           best_model: str, output_dir: str):
    groups = sorted(df_test[group_col].astype(str).unique())[:5]
    preds  = predictions[best_model]
    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 4),
                             sharey=True)
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle(f"Actual vs Predicted Scatter by Group — {best_model}",
                 fontweight="bold")
    for ax, grp, col in zip(axes, groups, PALETTE):
        mask = df_test[group_col].astype(str) == grp
        ax.scatter(df_test[actual_col].values[mask], preds[mask],
                   alpha=0.25, s=6, color=col)
        lim = [min(df_test[actual_col].values[mask].min(), preds[mask].min()),
               max(df_test[actual_col].values[mask].max(), preds[mask].max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_title(grp, fontsize=8)
        ax.set_xlabel("Actual (MU)", fontsize=7)
        if ax is axes[0]:
            ax.set_ylabel("Predicted (MU)", fontsize=7)
    plt.tight_layout()
    _save(fig, f"{output_dir}/model4_scatter.png")


def plot_group_mape(group_results: pd.DataFrame, output_dir: str):
    colors = ["#27ae60" if v < 5 else "#e74c3c"
              for v in group_results["MAPE (%)"]]
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(group_results.index, group_results["MAPE (%)"],
           color=colors, edgecolor="white", width=0.55)
    ax.axhline(5, color="black", lw=1.5, ls="--", label="5% target")
    ax.set_title("Per-Group MAPE — Test Set", fontweight="bold")
    ax.set_ylabel("MAPE (%)"); ax.tick_params(axis="x", rotation=30)
    ax.legend(); plt.tight_layout()
    _save(fig, f"{output_dir}/model5_group_mape.png")


def plot_feature_importance(pipeline, feature_cols: list,
                             model_name: str, output_dir: str):
    pre   = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]
    imp   = getattr(model, "feature_importances_", None)
    if imp is None:
        return None
    cat_cols  = [c for c in feature_cols if c in ("region", "state")]
    num_cols  = [c for c in feature_cols if c not in cat_cols]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(cat_cols))
    all_names = num_cols + cat_names
    imp_df    = (pd.DataFrame({"Feature": all_names, "Importance": imp})
                 .sort_values("Importance", ascending=False)
                 .head(20))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(imp_df["Feature"][::-1], imp_df["Importance"][::-1],
            color="#3498db", edgecolor="white")
    ax.set_xlabel("Feature Importance (Mean Decrease Impurity)")
    ax.set_title(f"Top 20 Feature Importances — {model_name}", fontweight="bold")
    plt.tight_layout()
    _save(fig, f"{output_dir}/model6_feature_importance.png")
    return imp_df


def plot_dsm_savings(dsm: dict, output_dir: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle("DSM Deviation Reduction — CERC 2024 Proxy", fontweight="bold")
    labels = ["Current\n(Schedule)", "With ML\nForecasting"]
    values = [dsm["current_deviation_mu"], dsm["improved_deviation_mu"]]
    axes[0].bar(labels, values, color=["#e74c3c", "#27ae60"],
                edgecolor="white", width=0.4)
    axes[0].set_ylabel("Total |Deviation| (MU)")
    axes[0].set_title("Deviation Comparison")
    for i, v in enumerate(values):
        axes[0].text(i, v * 1.01, f"{v:,.0f} MU", ha="center", fontsize=10)
    axes[1].bar(["Deviation\nReduction (%)", "DSM Savings\n(₹ Crore)"],
                [dsm["reduction_pct"], dsm["savings_crore"]],
                color=["#2980b9", "#e67e22"], edgecolor="white", width=0.4)
    axes[1].set_title("Financial Impact")
    for i, v in enumerate([dsm["reduction_pct"], dsm["savings_crore"]]):
        axes[1].text(i, v * 1.01, f"{v:,.1f}", ha="center", fontsize=10)
    plt.tight_layout()
    _save(fig, f"{output_dir}/model7_dsm_savings.png")


# =============================================================================
#  POWER BI EXCEL EXPORT
# =============================================================================

def export_powerbi_excel(df_test: pd.DataFrame,
                          predictions: dict,
                          actual_col: str,
                          program_col: str,
                          group_col: str,
                          test_results: dict,
                          dsm: dict,
                          output_dir: str) -> str:
    """
    Writes a 3-sheet Excel workbook ready for Power BI.
      Sheet 1 — Predictions  : date, group, actual, programme, all model predictions + error %
      Sheet 2 — Metrics       : MAPE, RMSE, MAE, R² for all models
      Sheet 3 — DSM_Scenarios : current vs ML-improved deviation and cost
    """
    fpath = f"{output_dir}/powerbi_dashboard_data.xlsx"
    print(f"\n[EXCEL] Writing Power BI export → {fpath}")

    # Sheet 1
    keep = ["date", group_col, actual_col]
    if program_col in df_test.columns:
        keep.append(program_col)
    pred_df = df_test[keep].copy()
    for name, preds in predictions.items():
        safe = name.replace(" ","_").replace("(","").replace(")","").lower()
        actual_arr = np.asarray(df_test[actual_col], dtype=np.float64)
        pred_df[f"pred_{safe}"]    = preds
        pred_df[f"err_{safe}_pct"] = (
            np.abs(actual_arr - preds) /
            np.clip(actual_arr, 1e-3, None) * 100
        )
    pred_df["date"] = pd.to_datetime(pred_df["date"])

    # Sheet 2
    metrics_df = pd.DataFrame(list(test_results.values()))

    # Sheet 3
    dsm_df = pd.DataFrame([
        {"Scenario": "Current (schedule)",    "Total Deviation (MU)": dsm["current_deviation_mu"],
         "Est. DSM Cost (₹ Cr)": dsm["current_cost_crore"]},
        {"Scenario": "With ML Forecasting",   "Total Deviation (MU)": dsm["improved_deviation_mu"],
         "Est. DSM Cost (₹ Cr)": dsm["improved_cost_crore"]},
        {"Scenario": "Savings",               "Total Deviation (MU)": dsm["current_deviation_mu"] - dsm["improved_deviation_mu"],
         "Est. DSM Cost (₹ Cr)": dsm["savings_crore"]},
    ])

    with pd.ExcelWriter(fpath, engine="openpyxl") as w:
        pred_df.to_excel(w, sheet_name="Predictions",   index=False)
        metrics_df.to_excel(w, sheet_name="Metrics",    index=False)
        dsm_df.to_excel(w, sheet_name="DSM_Scenarios",  index=False)

    print(f"  Saved: {os.path.basename(fpath)}")
    print("  Power BI: Get Data → Excel Workbook → select all 3 sheets")
    return fpath


# =============================================================================
#  ITEM 1 — ACF / PACF  (autocorrelation structure of the target variable)
# =============================================================================

def plot_acf_pacf(df: pd.DataFrame, group_col: str, actual_col: str,
                   output_dir: str, n_lags: int = 60):
    """
    ACF and PACF plots for the target variable per group.
    Justifies use of lag features and reveals seasonality structure.
    Plotted for first 4 groups to keep output manageable.
    """
    try:
        from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # type: ignore[import-untyped]
    except ImportError:
        print("[ACF] Install statsmodels:  pip install statsmodels")
        return

    groups = sorted(df[group_col].astype(str).unique())[:4]
    fig, axes = plt.subplots(len(groups), 2,
                             figsize=(14, 3.5 * len(groups)))
    if len(groups) == 1:
        axes = [axes]
    fig.suptitle(f"ACF & PACF of Daily Generation  ({actual_col})",
                 fontsize=13, fontweight="bold")

    for i, (grp, col) in enumerate(zip(groups, PALETTE)):
        series = (df[df[group_col].astype(str) == grp]
                  .sort_values("date")[actual_col]
                  .dropna()
                  .values)
        plot_acf(series,  lags=n_lags, ax=axes[i][0],
                 color=col, title=f"{grp} — ACF")
        plot_pacf(series, lags=n_lags, ax=axes[i][1], method="ywm",
                  color=col, title=f"{grp} — PACF")
        for ax in axes[i]:
            ax.set_xlabel("Lag (days)")
            ax.grid(ls="--", alpha=0.3)

    plt.tight_layout()
    _save(fig, f"{output_dir}/diag1_acf_pacf.png")


# =============================================================================
#  ITEM 2 — ADF Stationarity test
# =============================================================================

def run_adf_test(df: pd.DataFrame, group_col: str, actual_col: str,
                  output_dir: str) -> pd.DataFrame:
    """
    Augmented Dickey-Fuller test on the target series per group.
    H0: series has a unit root (non-stationary).
    p < 0.05 → stationary → confirms time-series structure for ML feature design.
    Saves results to CSV and prints a summary table.
    """
    try:
        from statsmodels.tsa.stattools import adfuller  # type: ignore[import-untyped]
    except ImportError:
        print("[ADF] Install statsmodels:  pip install statsmodels")
        return pd.DataFrame()

    rows = []
    for grp in sorted(df[group_col].astype(str).unique()):
        series = (df[df[group_col].astype(str) == grp]
                  .sort_values("date")[actual_col]
                  .dropna()
                  .values)
        if len(series) < 20:
            continue
        result      = adfuller(series, autolag="AIC")  # type: ignore[no-untyped-call]
        result_list = list(result)                       # flatten Unknown tuple → list
        adf_stat    = float(result_list[0])              # type: ignore[arg-type]
        p_val       = float(result_list[1])              # type: ignore[arg-type]
        lags_used   = int(float(result_list[2]))         # type: ignore[arg-type]
        n_obs       = int(float(result_list[3]))         # type: ignore[arg-type]
        crit_raw    = result_list[4]
        crit_vals: dict[str, float] = {
            str(k): float(v) for k, v in dict(crit_raw).items()  # type: ignore[call-overload]
        }
        rows.append({
            "Group"        : grp,
            "ADF Statistic": round(adf_stat, 4),
            "p-value"      : round(p_val, 4),
            "Lags Used"    : lags_used,
            "N Obs"        : n_obs,
            "Stationary?"  : "Yes (p<0.05)" if p_val < 0.05 else "No (p≥0.05)",
            "1% Critical"  : round(crit_vals.get("1%", 0.0), 4),
            "5% Critical"  : round(crit_vals.get("5%", 0.0), 4),
        })

    adf_df = pd.DataFrame(rows)
    print("\n[ADF] Stationarity Test Results:")
    print(adf_df.to_string(index=False))
    adf_df.to_csv(f"{output_dir}/diag2_adf_stationarity.csv", index=False)
    print(f"  → diag2_adf_stationarity.csv")

    # Bar chart of p-values
    fig, ax = plt.subplots(figsize=(max(8, len(adf_df) * 0.8), 4))
    colors = ["#27ae60" if float(p) < 0.05 else "#e74c3c" for p in adf_df["p-value"]]
    ax.bar(adf_df["Group"], adf_df["p-value"], color=colors, edgecolor="white", width=0.6)
    ax.axhline(0.05, color="black", lw=1.5, ls="--", label="p = 0.05 threshold")
    ax.set_title("ADF Test p-values by Group  (below dashed line = stationary)",
                 fontweight="bold")
    ax.set_ylabel("p-value"); ax.tick_params(axis="x", rotation=30)
    ax.legend()
    plt.tight_layout()
    _save(fig, f"{output_dir}/diag2_adf_stationarity.png")
    return adf_df


# =============================================================================
#  ITEM 3 — Residual analysis
# =============================================================================

def plot_residual_analysis(df_test: pd.DataFrame,
                            predictions: dict,
                            actual_col: str,
                            best_model: str,
                            output_dir: str):
    """
    Four-panel residual diagnostic for the best model:
      1. Residuals over time          — detects systematic drift
      2. Residual histogram + KDE     — checks normality
      3. QQ plot                      — normality check
      4. Residuals vs Fitted          — heteroscedasticity check
    """
    from scipy import stats

    preds   = predictions[best_model]
    actual  = np.asarray(df_test[actual_col], dtype=np.float64)
    resid   = actual - preds
    dates   = pd.to_datetime(df_test["date"].values)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"Residual Diagnostics — {best_model}", fontsize=13, fontweight="bold")

    # 1. Residuals over time
    axes[0, 0].plot(dates, resid, lw=0.6, color="#2c3e50", alpha=0.7)
    axes[0, 0].axhline(0, color="red", lw=1.5, ls="--")
    axes[0, 0].set_title("Residuals Over Time")
    axes[0, 0].set_ylabel("Residual (MU)"); axes[0, 0].grid(ls="--", alpha=0.3)

    # 2. Histogram + KDE
    axes[0, 1].hist(resid, bins=60, density=True, color="#3498db",
                    edgecolor="white", lw=0.3, alpha=0.75, label="Residuals")
    xr = np.linspace(resid.min(), resid.max(), 200)
    axes[0, 1].plot(xr, stats.norm.pdf(xr, resid.mean(), resid.std()),
                    color="red", lw=2, label="Normal fit")
    axes[0, 1].set_title("Residual Distribution")
    axes[0, 1].set_xlabel("Residual (MU)"); axes[0, 1].legend(fontsize=8)

    # 3. QQ plot — avoid scipy tuple unpacking (no type stubs → Pylance Unbound)
    osm_raw, osr_raw = stats.probplot(resid, dist="norm", fit=False)
    osm : np.ndarray = np.asarray(osm_raw, dtype=np.float64)
    osr : np.ndarray = np.asarray(osr_raw, dtype=np.float64)
    # Fit line manually so all types are explicit
    slope_arr             = np.polyfit(osm, osr, 1)
    slope_val  : float    = float(slope_arr[0])
    intercept_val: float  = float(slope_arr[1])
    corr       : float    = float(np.corrcoef(osm, osr)[0, 1])
    axes[1, 0].scatter(osm, osr, s=4, alpha=0.4, color="#9b59b6")
    axes[1, 0].plot(osm, slope_val * osm + intercept_val,
                    color="red", lw=1.5, label=f"R² = {corr**2:.3f}")
    axes[1, 0].set_title("Q-Q Plot (Normal)")
    axes[1, 0].set_xlabel("Theoretical Quantiles")
    axes[1, 0].set_ylabel("Sample Quantiles"); axes[1, 0].legend(fontsize=8)

    # 4. Residuals vs Fitted
    axes[1, 1].scatter(preds, resid, s=4, alpha=0.25, color="#e67e22")
    axes[1, 1].axhline(0, color="red", lw=1.5, ls="--")
    # Lowess smoother to show heteroscedasticity
    from statsmodels.nonparametric.smoothers_lowess import lowess  # type: ignore[import-untyped]
    lw_fit = lowess(resid, preds, frac=0.15)
    axes[1, 1].plot(lw_fit[:, 0], lw_fit[:, 1], color="blue", lw=2, label="LOWESS")
    axes[1, 1].set_title("Residuals vs Fitted")
    axes[1, 1].set_xlabel("Fitted (MU)"); axes[1, 1].set_ylabel("Residual (MU)")
    axes[1, 1].legend(fontsize=8)

    for ax in axes.flat:
        ax.grid(ls="--", alpha=0.3)

    plt.tight_layout()
    _save(fig, f"{output_dir}/diag3_residual_analysis.png")


# =============================================================================
#  ITEM 4 — Learning curves
# =============================================================================

def plot_learning_curves(pipeline,
                          X_train: pd.DataFrame,
                          y_train: np.ndarray,
                          model_name: str,
                          output_dir: str,
                          n_points: int = 8):
    """
    Training vs. validation MAPE as training set size grows.
    Diagnoses overfitting (gap between train/val) or underfitting (both high).
    Uses TimeSeriesSplit to preserve temporal order.
    """
    from sklearn.model_selection import TimeSeriesSplit

    n      = len(X_train)
    sizes  = np.linspace(0.15, 1.0, n_points)
    tscv   = TimeSeriesSplit(n_splits=3)

    train_mapes, val_mapes, size_labels = [], [], []

    for frac in sizes:
        n_use   = max(int(n * frac), 50)
        X_sub   = X_train.iloc[:n_use]
        y_sub   = y_train[:n_use]
        t_scores, v_scores = [], []

        for tr_idx, va_idx in tscv.split(X_sub):
            if len(tr_idx) < 10 or len(va_idx) < 5:
                continue
            from sklearn.base import clone
            p = clone(pipeline)
            p.fit(X_sub.iloc[tr_idx], y_sub[tr_idx])

            tr_pred = p.predict(X_sub.iloc[tr_idx])
            va_pred = p.predict(X_sub.iloc[va_idx])

            from sklearn.metrics import mean_absolute_percentage_error as mape_fn
            mask_t = y_sub[tr_idx] != 0
            mask_v = y_sub[va_idx] != 0
            if mask_t.sum() > 0:
                t_scores.append(mape_fn(y_sub[tr_idx][mask_t], tr_pred[mask_t]) * 100)
            if mask_v.sum() > 0:
                v_scores.append(mape_fn(y_sub[va_idx][mask_v], va_pred[mask_v]) * 100)

        if t_scores and v_scores:
            train_mapes.append(np.mean(t_scores))
            val_mapes.append(np.mean(v_scores))
            size_labels.append(n_use)

    if not train_mapes:
        print("[LC] Not enough data for learning curves.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(size_labels, train_mapes, "o-", color="#2ecc71", lw=2,
            label="Training MAPE")
    ax.plot(size_labels, val_mapes,   "s--", color="#e74c3c", lw=2,
            label="Validation MAPE")
    ax.fill_between(size_labels, train_mapes, val_mapes, alpha=0.1, color="grey",
                    label="Generalisation gap")
    ax.set_xlabel("Training Set Size (rows)")
    ax.set_ylabel("MAPE (%)")
    ax.set_title(f"Learning Curves — {model_name}", fontweight="bold")
    ax.axhline(5.0, color="black", lw=1, ls=":", label="5% target")
    ax.legend(fontsize=9); ax.grid(ls="--", alpha=0.35)
    plt.tight_layout()
    _save(fig, f"{output_dir}/diag4_learning_curves_{model_name.replace(' ','_').lower()}.png")


# =============================================================================
#  ITEM 5 — Diebold-Mariano results chart
# =============================================================================

def plot_dm_results(dm_results: dict, output_dir: str):
    """
    Bar chart of DM test p-values comparing each model against the benchmark.
    Green = significantly better than benchmark, red = not significant.
    """
    if not dm_results:
        return

    models  = list(dm_results.keys())
    pvalues = [dm_results[m]["p-value"] for m in models]
    sig     = [dm_results[m]["Significant"] for m in models]
    colors  = ["#27ae60" if s else "#e74c3c" for s in sig]

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.5), 5))
    bars = ax.bar(models, pvalues, color=colors, edgecolor="white", width=0.5)
    ax.axhline(0.05, color="black", lw=1.5, ls="--", label="p = 0.05 threshold")
    for bar, pv in zip(bars, pvalues):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"p={pv:.3f}", ha="center", fontsize=9)
    ax.set_title("Diebold-Mariano Test: Is Each Model Significantly Better Than Baseline?",
                 fontweight="bold")
    ax.set_ylabel("p-value (one-sided)")
    ax.set_xlabel("Challenger Model (vs Linear Regression baseline)")
    ax.legend(fontsize=9); ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    _save(fig, f"{output_dir}/diag5_diebold_mariano.png")


# =============================================================================
#  ITEM 6 — CV fold results chart + CSV
# =============================================================================

def plot_cv_results(cv_results: dict, output_dir: str) -> pd.DataFrame:
    """
    Box plot of per-fold MAPE for each model + saves fold-level CSV.
    """
    models     = list(cv_results.keys())
    fold_data  = [cv_results[m] for m in models]

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.8), 5))
    bp = ax.boxplot(fold_data, tick_labels=models, patch_artist=True,
                    medianprops=dict(color="black", lw=2))
    for patch, col in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(col); patch.set_alpha(0.6)
    ax.axhline(5.0, color="red", lw=1.5, ls="--", label="5% target")
    ax.set_title(f"Cross-Validation MAPE Distribution ({len(fold_data[0])}-fold TimeSeriesSplit)",
                 fontweight="bold")
    ax.set_ylabel("MAPE (%)")
    ax.legend(fontsize=9); ax.grid(axis="y", ls="--", alpha=0.35)
    plt.tight_layout()
    _save(fig, f"{output_dir}/diag6_cv_fold_results.png")

    # Build tidy CSV: one row per model per fold
    rows = []
    for name, scores in cv_results.items():
        for fold_i, score in enumerate(scores, 1):
            rows.append({"Model": name, "Fold": fold_i, "MAPE (%)": round(float(score), 3)})
    cv_df = pd.DataFrame(rows)
    cv_df.to_csv(f"{output_dir}/diag6_cv_fold_results.csv", index=False)
    print(f"  → diag6_cv_fold_results.csv")
    return cv_df


# =============================================================================
#  ITEM 7 — Data cleaning summary report
# =============================================================================

def save_cleaning_report(cleaning_log: list, output_dir: str) -> pd.DataFrame:
    """
    Saves a structured CSV log of every data cleaning action taken.
    Each entry in cleaning_log is a dict with keys:
      Step, Dataset, Column, Action, Rows_Affected, Method, Rationale
    """
    report_df = pd.DataFrame(cleaning_log)
    fpath = f"{output_dir}/cleaning_report.csv"
    report_df.to_csv(fpath, index=False)
    print(f"\n[CLEANING REPORT] {len(report_df)} steps logged → {fpath}")
    print(report_df.to_string(index=False))
    return report_df