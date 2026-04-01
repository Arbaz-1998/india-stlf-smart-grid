# =============================================================================
#  features.py  —  Feature engineering  (strictly no data leakage)
#  All lag / rolling features use shift(n ≥ 1), so only past values are used.
# =============================================================================

import numpy as np
import pandas as pd

import config


# ── Temporal features ─────────────────────────────────────────────────────────

def _add_temporal(df: pd.DataFrame) -> pd.DataFrame:
    df["day_of_week"]       = df["date"].dt.dayofweek       # 0 = Mon, 6 = Sun
    df["day_of_month"]      = df["date"].dt.day
    df["month"]             = df["date"].dt.month
    df["quarter"]           = df["date"].dt.quarter
    df["year"]              = df["date"].dt.year
    df["is_weekend"]        = (df["day_of_week"] >= 5).astype("int8")
    # Approximate Indian high-demand / festival months
    df["is_festival_month"] = df["month"].isin([1, 3, 8, 10, 11]).astype("int8")
    # Linear year trend (captures long-run demand growth)
    df["year_trend"]        = (df["year"] - df["year"].min()).astype("int16")

    # Cyclical encoding — removes cliff effects at month/week boundaries
    df["month_sin"] = np.sin(2 * np.pi * df["month"]       / 12).astype("float32")
    df["month_cos"] = np.cos(2 * np.pi * df["month"]       / 12).astype("float32")
    df["dow_sin"]   = np.sin(2 * np.pi * df["day_of_week"] / 7 ).astype("float32")
    df["dow_cos"]   = np.cos(2 * np.pi * df["day_of_week"] / 7 ).astype("float32")
    df["dom_sin"]   = np.sin(2 * np.pi * df["day_of_month"]/ 31).astype("float32")
    df["dom_cos"]   = np.cos(2 * np.pi * df["day_of_month"]/ 31).astype("float32")
    return df


# ── Lag and rolling features ──────────────────────────────────────────────────

def _add_lag_rolling(df: pd.DataFrame,
                     group_col: str,
                     actual_col: str,
                     program_col: str,
                     deviation_col: str) -> pd.DataFrame:
    grp = df.groupby(group_col, observed=True)

    # Lag actuals  (1, 2, 3, 7, 14, 30, 364 days)
    for lag in [1, 2, 3, 7, 14, 30, 364]:
        df[f"lag_{lag}d_actual"]  = grp[actual_col].shift(lag).astype("float32")

    # Lag programme  (1, 7, 14 days)
    for lag in [1, 7, 14]:
        df[f"lag_{lag}d_program"] = grp[program_col].shift(lag).astype("float32")

    # Rolling statistics over windows [7, 14, 30] days
    # shift(1) inside transform ensures the window ends the day before
    for w in [7, 14, 30]:
        shifted = grp[actual_col].shift(1)
        df[f"roll_{w}d_mean"] = shifted.transform(
            lambda s: s.rolling(w, min_periods=max(1, w // 2)).mean()
        ).astype("float32")
        df[f"roll_{w}d_std"] = shifted.transform(
            lambda s: s.rolling(w, min_periods=max(1, w // 2)).std()
        ).astype("float32")
        df[f"roll_{w}d_max"] = shifted.transform(
            lambda s: s.rolling(w, min_periods=max(1, w // 2)).max()
        ).astype("float32")

    # Deviation lags (scheduling error history)
    df["lag1_deviation"]      = grp[deviation_col].shift(1).astype("float32")
    df["lag7_deviation"]      = grp[deviation_col].shift(7).astype("float32")
    df["roll7_deviation_abs"] = (
        grp[deviation_col].shift(1)
        .transform(lambda s: s.abs().rolling(7, min_periods=1).mean())
    ).astype("float32")

    return df


# ── Capacity features ─────────────────────────────────────────────────────────

def _add_capacity_features(df: pd.DataFrame,
                            cap_col: str,
                            avail_col: "str | None" = None,
                            program_col: "str | None" = None) -> pd.DataFrame:
    denom = df[cap_col].replace(0, np.nan)
    if avail_col and avail_col in df.columns:
        df["cap_utilisation"] = (df[avail_col] / denom).clip(0, 1).astype("float32")
    if program_col and program_col in df.columns:
        # Programme as a fraction of theoretical max daily output (MW→MWh→MU)
        df["program_per_cap"] = (
            df[program_col] / (denom * 24 / 1000)
        ).astype("float32")
    return df


# ── Public API ─────────────────────────────────────────────────────────────────

def engineer_region_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Feature engineering for region-level modelling.
    Returns (enriched_df, feature_column_list).
    """
    df = df.copy().sort_values(["region", "date"]).reset_index(drop=True)
    df = _add_temporal(df)
    df = _add_lag_rolling(df,
                          group_col     ="region",
                          actual_col    ="gen_actual_mu",
                          program_col   ="gen_program_mu",
                          deviation_col ="deviation_day_mu")
    df = _add_capacity_features(df,
                                cap_col    ="monitored_cap_mw",
                                avail_col  ="available_cap_mw",
                                program_col="gen_program_mu")

    feature_cols = [
        # Programme & capacity
        "gen_program_mu", "monitored_cap_mw", "available_cap_mw",
        "cap_utilisation", "program_per_cap",
        # Temporal
        "day_of_week", "day_of_month", "month", "quarter", "year_trend",
        "is_weekend", "is_festival_month",
        "month_sin", "month_cos", "dow_sin", "dow_cos", "dom_sin", "dom_cos",
        # Lag actuals
        "lag_1d_actual", "lag_2d_actual", "lag_3d_actual",
        "lag_7d_actual", "lag_14d_actual", "lag_30d_actual", "lag_364d_actual",
        # Lag programmes
        "lag_1d_program", "lag_7d_program", "lag_14d_program",
        # Rolling
        "roll_7d_mean",  "roll_14d_mean",  "roll_30d_mean",
        "roll_7d_std",   "roll_14d_std",
        "roll_7d_max",
        # Deviation history
        "lag1_deviation", "lag7_deviation", "roll7_deviation_abs",
        # Categorical
        "region",
    ]

    # Drop rows where any lag/rolling col is NaN (first ~30 rows per group)
    lag_cols = [c for c in feature_cols if c.startswith(("lag_", "roll_"))]
    df.dropna(subset=lag_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Keep only cols that actually exist (guard against optional ones)
    feature_cols = [c for c in feature_cols if c in df.columns]
    return df, feature_cols


def engineer_state_features(df_state: pd.DataFrame,
                             df_region: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """
    Feature engineering for state-level modelling.
    Merges state-day table with region-level available capacity and deviation %.
    Returns (enriched_df, feature_column_list).
    """
    df_state  = df_state.copy()
    df_region = df_region.copy()

    # Join key normalisation
    df_state["region_upper"]  = df_state["region"].astype(str).str.upper().str.strip()
    df_region["region_upper"] = df_region["region"].astype(str).str.upper().str.strip()

    # Bring available capacity and deviation % from region dataset
    region_slim = (
        df_region[["region_upper", "date", "available_cap_mw", "deviation_pct"]]
        .rename(columns={"available_cap_mw": "region_available_mw",
                         "deviation_pct"   : "region_dev_pct"})
    )
    df = df_state.merge(region_slim, on=["region_upper", "date"], how="left")
    df.drop(columns=["region_upper"], inplace=True)

    df = df.sort_values(["state", "date"]).reset_index(drop=True)
    df = _add_temporal(df)
    df = _add_lag_rolling(df,
                          group_col     ="state",
                          actual_col    ="total_gen_actual",
                          program_col   ="total_gen_program",
                          deviation_col ="deviation_mu")
    df = _add_capacity_features(df,
                                cap_col    ="total_monitored_mw",
                                program_col="total_gen_program")

    share_cols  = [c for c in df.columns if c.startswith("share_")]
    outage_cols = ["outage_ratio"] if "outage_ratio" in df.columns else []
    coal_cols   = ["coal_available", "coal_stock_mean"] if "coal_available" in df.columns else []

    feature_cols = [
        # Programme & capacity
        "total_gen_program", "total_monitored_mw", "program_per_cap",
        "region_available_mw",
        # Source mix
        *share_cols,
        # Outage & coal
        *outage_cols, *coal_cols,
        # Temporal
        "day_of_week", "day_of_month", "month", "quarter", "year_trend",
        "is_weekend", "is_festival_month",
        "month_sin", "month_cos", "dow_sin", "dow_cos", "dom_sin", "dom_cos",
        # Lag actuals
        "lag_1d_actual", "lag_2d_actual", "lag_3d_actual",
        "lag_7d_actual", "lag_14d_actual", "lag_30d_actual", "lag_364d_actual",
        # Lag programmes
        "lag_1d_program", "lag_7d_program", "lag_14d_program",
        # Rolling
        "roll_7d_mean", "roll_14d_mean", "roll_30d_mean",
        "roll_7d_std",  "roll_7d_max",
        # Deviation history
        "lag1_deviation", "lag7_deviation", "roll7_deviation_abs",
        # Region context
        "region_dev_pct",
        # Categoricals
        "state", "region",
    ]

    lag_cols = [c for c in feature_cols
                if c.startswith(("lag_", "roll_")) and c in df.columns]
    df.dropna(subset=lag_cols, inplace=True)
    df.reset_index(drop=True, inplace=True)

    feature_cols = [c for c in feature_cols if c in df.columns]
    return df, feature_cols
