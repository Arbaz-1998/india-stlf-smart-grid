#!/usr/bin/env python3
# =============================================================================
#  main.py  —  STLF Pipeline Orchestrator
#
#  Usage
#  ─────
#  python main.py                          # uses settings in config.py
#  python main.py --granularity region     # quick test (~2 min, no 1.7M file needed)
#  python main.py --granularity state      # full state-level run (recommended)
#  python main.py --granularity state --tune   # + GridSearchCV tuning (~30–60 min)
#  python main.py --granularity state --lstm   # + LSTM extension (needs tensorflow)
# =============================================================================

import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_percentage_error,
                             mean_squared_error, r2_score)

import config
import data_loader
import features as feat
import impute
import models
import visualise as viz


# ── Utilities ─────────────────────────────────────────────────────────────────

def banner(text: str):
    print("\n" + "═" * 72)
    print(f"  {text}")
    print("═" * 72)


def per_group_breakdown(df_test: pd.DataFrame,
                         preds: np.ndarray,
                         actual_col: str,
                         group_col: str) -> pd.DataFrame:
    """
    Per-group MAPE / RMSE / R² breakdown.

    Groups whose mean actual generation < config.MIN_GENERATION_MU_FOR_MAPE
    are flagged as 'Micro' in the 'Note' column and excluded from the
    filtered headline MAPE printed at the end of the table.
    """
    rows = []
    threshold = config.MIN_GENERATION_MU_FOR_MAPE

    for grp in sorted(df_test[group_col].astype(str).unique()):
        mask   = df_test[group_col].astype(str) == grp
        yt     = df_test[actual_col].values[mask]
        yp     = preds[mask]
        m      = yt != 0
        mean_actual = float(np.mean(yt))
        is_micro    = threshold > 0 and mean_actual < threshold

        mape = round(mean_absolute_percentage_error(yt[m], yp[m]) * 100, 2) \
               if m.sum() > 0 else float("nan")

        rows.append({
            "Group"       : grp,
            "MAPE (%)"    : mape,
            "RMSE (MU)"   : round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
            "R²"          : round(float(r2_score(yt, yp)), 4),
            "Mean Gen(MU)": round(mean_actual, 2),
            "N"           : int(mask.sum()),
            "Note"        : f"Micro (<{threshold} MU)" if is_micro else "",
        })

    df_grp = pd.DataFrame(rows).set_index("Group")

    # Compute and print filtered headline
    included = df_grp[df_grp["Note"] == ""]
    excluded = df_grp[df_grp["Note"] != ""]

    if threshold > 0 and len(excluded) > 0:
        filtered_mape = included["MAPE (%)"].mean()
        print(f"\n  ── Micro-state filter (mean gen < {threshold} MU) ──────────────")
        print(f"  Excluded from headline MAPE : {list(excluded.index)}")
        print(f"  Filtered headline MAPE      : {filtered_mape:.2f}%  "
              f"({len(included)} states)")
        print(f"  Full (unfiltered) MAPE      : {df_grp['MAPE (%)'].mean():.2f}%  "
              f"({len(df_grp)} states)")

    return df_grp


def compute_dsm(y_actual: np.ndarray,
                y_program: np.ndarray,
                y_predicted: np.ndarray) -> dict:
    """Estimate DSM deviation reduction and ₹ savings under CERC 2024 proxy."""
    curr_dev  = np.abs(y_actual - y_program).sum()
    model_dev = np.abs(y_actual - y_predicted).sum()
    reduction = np.clip(
        np.abs(y_actual - y_program) - np.abs(y_actual - y_predicted), 0, None
    )
    savings_cr  = reduction.sum() * 1e6 * config.DSM_RATE_INR_PER_KWH / 1e7
    red_pct     = (1 - model_dev / (curr_dev + 1e-9)) * 100
    curr_cr     = curr_dev  * 1e6 * config.DSM_RATE_INR_PER_KWH / 1e7
    improved_cr = model_dev * 1e6 * config.DSM_RATE_INR_PER_KWH / 1e7
    return {
        "current_deviation_mu"  : round(float(curr_dev),   1),
        "improved_deviation_mu" : round(float(model_dev),  1),
        "reduction_pct"         : round(float(red_pct),    1),
        "savings_crore"         : round(float(savings_cr), 2),
        "current_cost_crore"    : round(float(curr_cr),    2),
        "improved_cost_crore"   : round(float(improved_cr),2),
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="STLF ML Pipeline")
    parser.add_argument("--granularity", choices=["region", "state"],
                        default=config.GRANULARITY,
                        help="Modelling granularity (default: config.GRANULARITY)")
    parser.add_argument("--tune",  action="store_true",
                        help="Run GridSearchCV hyperparameter optimisation")
    parser.add_argument("--lstm",  action="store_true",
                        help="Train LSTM model (requires: pip install tensorflow)")
    args = parser.parse_args()

    config.GRANULARITY = args.granularity
    if args.tune:
        config.RUN_HYPERPARAMETER_SEARCH = True
    if args.lstm:
        config.RUN_LSTM = True

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    t0 = time.time()

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — LOAD DATA
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 1 — LOADING DATA")
    df_region      = data_loader.load_region_data()
    df_state_daily : pd.DataFrame = pd.DataFrame()
    df_station_agg : pd.DataFrame = pd.DataFrame()

    # Cleaning log — every step appends here; saved to CSV at the end (Item 7)
    cleaning_log: list = []

    if config.GRANULARITY == "state":
        if not os.path.exists(config.STATION_FILE):
            print(f"\n[ERROR] Station file not found: {config.STATION_FILE}")
            print("  • Update STATION_FILE in config.py, or")
            print("  • Run with --granularity region for a quick test")
            sys.exit(1)
        n_raw          = sum(1 for _ in open(config.STATION_FILE)) - 1
        df_station_agg = data_loader.load_station_data_chunked()
        df_state_daily = data_loader.build_state_daily(df_station_agg)
        n_after        = len(df_station_agg)

        cleaning_log += [
            {"Step": 1,  "Dataset": "Station", "Column": "ALL",
             "Action": "Load & rename columns",
             "Rows_Before": n_raw, "Rows_After": n_raw, "Rows_Affected": 0,
             "Method": "pd.read_csv chunked",
             "Rationale": "1.7M row CSV loaded in chunks to control RAM usage"},
            {"Step": 2,  "Dataset": "Station", "Column": "gen_actual_mu / gen_program_mu",
             "Action": "Active-state filter",
             "Rows_Before": n_raw, "Rows_After": n_after, "Rows_Affected": n_raw - n_after,
             "Method": "Remove negative gen, zero capacity, both-zero rows",
             "Rationale": "Removes uncommissioned / erroneous / reporting-gap records"},
            {"Step": 3,  "Dataset": "Station", "Column": "coal_stock",
             "Action": "Binary flag created; numeric value NOT imputed",
             "Rows_Before": n_after, "Rows_After": n_after, "Rows_Affected": 1_486_630,
             "Method": "coal_available = 1 if coal_stock is not null else 0",
             "Rationale": "85.6% missing — median imputation would fabricate data for 6/7 rows"},
            {"Step": 4,  "Dataset": "Station", "Column": "monitored_cap_mw",
             "Action": "Forward-fill within station → median per station → median per type",
             "Rows_Before": n_after, "Rows_After": n_after, "Rows_Affected": 26_151,
             "Method": "groupby(station).ffill(limit=3) → station median → type median",
             "Rationale": "Capacity is physically fixed; nearest value is most accurate"},
            {"Step": 5,  "Dataset": "Station", "Column": "gen_program_mu / gen_actual_mu",
             "Action": "Forward-fill within station (max 3 days)",
             "Rows_Before": n_after, "Rows_After": n_after, "Rows_Affected": 263,
             "Method": "groupby(station).ffill(limit=3)",
             "Rationale": "0.015% missing — reporting gap, not actual zero generation"},
            {"Step": 6,  "Dataset": "Station", "Column": "outage_cap_mw",
             "Action": "Fill NaN with 0.0",
             "Rows_Before": n_after, "Rows_After": n_after, "Rows_Affected": 624,
             "Method": "fillna(0.0)",
             "Rationale": "Missing outage capacity means no outage was in progress"},
            {"Step": 7,  "Dataset": "Station", "Column": "sector",
             "Action": "Clean mis-entered labels → mode per station → mode per region",
             "Rows_Before": n_after, "Rows_After": n_after, "Rows_Affected": 327_577,
             "Method": "Remove outage labels; mode per station; fallback mode per region",
             "Rationale": "Sector is legally fixed per station — station mode is most accurate"},
        ]

    cleaning_log += [
        {"Step": 8,  "Dataset": "Region", "Column": "ALL",
         "Action": "Validation only — zero nulls found",
         "Rows_Before": len(df_region), "Rows_After": len(df_region), "Rows_Affected": 0,
         "Method": "audit_missing()",
         "Rationale": "Region dataset (15,000 rows) has no missing values"},
        {"Step": 9,  "Dataset": "Both", "Column": "lag/rolling features",
         "Action": "Residual NaN handling in model pipeline",
         "Rows_Before": "-", "Rows_After": "-", "Rows_Affected": "-",
         "Method": "SimpleImputer(strategy='median') in sklearn ColumnTransformer",
         "Rationale": "Lag features at series boundaries produce NaN; imputed at model time"},
    ]

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — EXPLORATORY DATA ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 2 — EXPLORATORY DATA ANALYSIS")

    if config.GRANULARITY == "region":
        df_eda    = df_region
        grp_col   = "region"
        act_col   = "gen_actual_mu"
        prog_col  = "gen_program_mu"
        dev_col   = "deviation_day_mu"
        dev_pct   = "deviation_pct"
    else:
        df_eda    = df_state_daily
        grp_col   = "state"
        act_col   = "total_gen_actual"
        prog_col  = "total_gen_program"
        dev_col   = "deviation_mu"
        dev_pct   = "deviation_mu"   # no pct col at station level

    viz.eda_generation_timeseries(df_eda, grp_col, act_col, config.OUTPUT_DIR)
    viz.eda_seasonal_monthly(df_eda, grp_col, act_col, config.OUTPUT_DIR)
    viz.eda_dayofweek(df_eda, grp_col, act_col, config.OUTPUT_DIR)
    viz.eda_yoy_growth(df_eda, grp_col, act_col, config.OUTPUT_DIR)
    viz.eda_deviation(df_eda, grp_col, dev_col, config.OUTPUT_DIR)
    viz.eda_seasonal_heatmap(df_eda, act_col, config.OUTPUT_DIR)
    viz.eda_programme_vs_actual(df_eda, grp_col, prog_col, act_col, config.OUTPUT_DIR)
    viz.eda_deviation_trend(df_eda, grp_col, dev_pct, dev_col, config.OUTPUT_DIR)

    # Item 1 — ACF / PACF
    viz.plot_acf_pacf(df_eda, grp_col, act_col, config.OUTPUT_DIR)

    # Item 2 — ADF stationarity test
    adf_df = viz.run_adf_test(df_eda, grp_col, act_col, config.OUTPUT_DIR)

    if config.GRANULARITY == "region" and "available_cap_mw" in df_region.columns:
        viz.eda_capacity_utilisation(df_region, "region", config.OUTPUT_DIR)

    # Missing value chart (uses raw column names before rename — load a mini preview)
    try:
        df_raw_preview = pd.read_csv(config.STATION_FILE, nrows=5000)
        viz.eda_missing_values(df_raw_preview, df_region, config.OUTPUT_DIR)
    except Exception:
        pass   # skip if station file not available

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — FEATURE ENGINEERING
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 3 — FEATURE ENGINEERING")

    if config.GRANULARITY == "region":
        df_feat, feature_cols = feat.engineer_region_features(df_region)
        actual_col  = "gen_actual_mu"
        program_col = "gen_program_mu"
        group_col   = "region"
    else:
        df_feat, feature_cols = feat.engineer_state_features(df_state_daily, df_region)
        actual_col  = "total_gen_actual"
        program_col = "total_gen_program"
        group_col   = "state"

    print(f"  Features     : {len(feature_cols)}")
    print(f"  Rows (post-engineering): {len(df_feat):,}")
    print(f"  Feature list : {feature_cols}")

    viz.eda_correlation_matrix(df_feat, feature_cols, config.OUTPUT_DIR)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4 — CHRONOLOGICAL TRAIN / VAL / TEST SPLIT
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 4 — TRAIN / VAL / TEST SPLIT  (chronological)")

    df_s = df_feat.sort_values("date").reset_index(drop=True)
    n    = len(df_s)
    tr   = int(n * config.TRAIN_RATIO)
    va   = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))

    df_train = df_s.iloc[:tr]
    df_val   = df_s.iloc[tr:va]
    df_test  = df_s.iloc[va:]

    for label, d in [("Train", df_train), ("Val", df_val), ("Test", df_test)]:
        print(f"  {label:5s}: {d['date'].min().date()} → {d['date'].max().date()}"
              f"  ({len(d):,} rows)")

    X_train = df_train[feature_cols]
    y_train = np.asarray(df_train[actual_col], dtype=np.float32)
    X_val   = df_val[feature_cols]
    y_val   = np.asarray(df_val[actual_col], dtype=np.float32)
    X_test  = df_test[feature_cols]
    y_test  = np.asarray(df_test[actual_col], dtype=np.float32)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5 — TRAIN MODELS
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 5 — TRAINING MODELS")

    pipelines, val_results, test_results, test_preds, cv_results = \
        models.build_and_train_models(
            X_train, y_train, X_val, y_val, X_test, y_test,
            feature_cols=feature_cols,
        )

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 6 — RESULTS SUMMARY
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 6 — TEST SET RESULTS  (held-out, evaluated once)")

    df_results = pd.DataFrame(list(test_results.values())).set_index("Model")
    print(df_results.to_string())
    _best_raw  = df_results["MAPE (%)"].idxmin()
    best_model = str(_best_raw)                       # idxmin() → int|str; cast to str
    best_mape  = float(df_results["MAPE (%)"].min())  # .min() returns a plain Python float
    print(f"\n  ★ Best model : {best_model}")
    print(f"  ★ Best MAPE  : {best_mape:.2f}%  "
          f"({'✓ Below 5% target' if best_mape < 5.0 else '↑ Above 5% — see tuning / full dataset'})")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 7 — PER-GROUP BREAKDOWN
    # ══════════════════════════════════════════════════════════════════════════
    banner(f"STEP 7 — PER-GROUP MAPE  ({best_model})")
    group_results = per_group_breakdown(
        df_test, test_preds[best_model], actual_col, group_col)
    print(group_results.to_string())

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 8 — DSM SAVINGS
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 8 — DSM PENALTY SAVINGS  (CERC 2024 proxy)")
    y_prog = np.asarray(df_test[program_col], dtype=np.float32)
    dsm    = compute_dsm(y_test, y_prog, test_preds[best_model])
    print(f"  Current (schedule) deviation : {dsm['current_deviation_mu']:,.1f} MU")
    print(f"  Model-predicted deviation    : {dsm['improved_deviation_mu']:,.1f} MU")
    print(f"  Deviation reduction          : {dsm['reduction_pct']:.1f}%")
    print(f"  Estimated DSM savings        : ₹{dsm['savings_crore']:,.2f} Crore")
    print(f"  (proxy rate: ₹{config.DSM_RATE_INR_PER_KWH}/kWh — CERC 2024)")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 9 — SHAP ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    if config.RUN_SHAP:
        best_tree = next(
            (m for m in [best_model, "XGBoost", "Random Forest"] if m in pipelines),
            None
        )
        if best_tree:
            banner(f"STEP 9 — SHAP ANALYSIS  ({best_tree})")
            shap_df = models.run_shap_analysis(
                pipelines[best_tree], X_test, feature_cols,
                best_tree, config.OUTPUT_DIR
            )
            if not shap_df.empty:
                shap_df.to_csv(f"{config.OUTPUT_DIR}/shap_values.csv", index=False)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 10 — LSTM  (optional)
    # ══════════════════════════════════════════════════════════════════════════
    if config.RUN_LSTM and models.TF_AVAILABLE:
        banner("STEP 10 — LSTM EXTENSION")
        lstm_forecaster = models.LSTMForecaster()
        num_feat_cols   = [c for c in feature_cols if c not in ("region", "state")]
        lstm_df = lstm_forecaster.fit_predict(
            df=df_feat,
            group_col       =group_col,
            num_feat_cols   =num_feat_cols,
            target_col      =actual_col,
            train_end_date  =str(df_train["date"].max().date()),
            val_end_date    =str(df_val["date"].max().date()),
        )
        if not lstm_df.empty:
            mape_lstm = lstm_df["lstm_error_pct"].mean()
            print(f"  LSTM mean MAPE over test groups: {mape_lstm:.2f}%")
            lstm_df.to_csv(f"{config.OUTPUT_DIR}/lstm_predictions.csv", index=False)
            test_results["LSTM"] = models.evaluate_predictions(
                np.asarray(lstm_df[actual_col], dtype=np.float32),
                np.asarray(lstm_df["lstm_predicted"], dtype=np.float32),
                label="LSTM",
            )
            test_preds["LSTM"] = np.asarray(lstm_df["lstm_predicted"], dtype=np.float32)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 11 — MODEL DIAGNOSTICS & CHARTS
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 11 — MODEL DIAGNOSTICS & CHARTS")

    # Standard model charts
    viz.plot_model_comparison(test_results, config.OUTPUT_DIR)
    viz.plot_actual_vs_predicted(df_test, test_preds, group_col,
                                  actual_col, str(best_model), config.OUTPUT_DIR)
    viz.plot_residuals(df_test, test_preds, actual_col, config.OUTPUT_DIR)
    viz.plot_scatter_by_group(df_test, test_preds, group_col,
                               actual_col, str(best_model), config.OUTPUT_DIR)
    viz.plot_group_mape(group_results, config.OUTPUT_DIR)
    viz.plot_dsm_savings(dsm, config.OUTPUT_DIR)

    best_tree = next(
        (m for m in ["XGBoost", "Random Forest"] if m in pipelines), None
    )
    if best_tree:
        imp_df = viz.plot_feature_importance(
            pipelines[best_tree], feature_cols, best_tree, config.OUTPUT_DIR)
        if imp_df is not None:
            imp_df.to_csv(f"{config.OUTPUT_DIR}/feature_importance.csv", index=False)

    # Item 3 — Residual diagnostics (4-panel: time, histogram, QQ, fitted)
    banner("STEP 11a — RESIDUAL DIAGNOSTICS")
    viz.plot_residual_analysis(df_test, test_preds, actual_col,
                               str(best_model), config.OUTPUT_DIR)

    # Item 4 — Learning curves for best model
    banner("STEP 11b — LEARNING CURVES")
    viz.plot_learning_curves(pipelines[best_model], X_train, y_train,
                             best_model, config.OUTPUT_DIR)

    # Item 5 — Diebold-Mariano test (challenger vs Linear Regression baseline)
    banner("STEP 11c — DIEBOLD-MARIANO SIGNIFICANCE TEST")
    dm_results: dict = {}
    benchmark_name   = "Linear Regression"
    if benchmark_name in test_preds:
        for challenger in test_preds:
            if challenger == benchmark_name:
                continue
            dm = models.diebold_mariano_test(
                y_test,
                test_preds[benchmark_name],
                test_preds[challenger],
            )
            dm_results[challenger] = dm
            print(f"  {challenger:20s} → DM={dm['DM Statistic']:+.3f}  "
                  f"p={dm['p-value']:.3f}  {dm['Conclusion']}")
        viz.plot_dm_results(dm_results, config.OUTPUT_DIR)
        # Save DM table to CSV
        dm_df = pd.DataFrame([
            {"Model": k, **v} for k, v in dm_results.items()
        ])
        os.makedirs(f"{config.OUTPUT_DIR}/csv", exist_ok=True)
        dm_df.to_csv(f"{config.OUTPUT_DIR}/csv/diag5_dm_test.csv", index=False)
        print(f"  → diag5_dm_test.csv")
    else:
        print(f"  [SKIP] Benchmark '{benchmark_name}' not in results — "
              f"enable RUN_LINEAR in config.py")

    # Item 6 — CV fold results chart + CSV
    banner("STEP 11d — CROSS-VALIDATION FOLD RESULTS")
    cv_df = viz.plot_cv_results(cv_results, config.OUTPUT_DIR)

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 12 — SAVE ALL CSVs + POWER BI EXCEL
    # ══════════════════════════════════════════════════════════════════════════
    banner("STEP 12 — SAVING ALL OUTPUTS")

    csv_dir = f"{config.OUTPUT_DIR}/csv"
    os.makedirs(csv_dir, exist_ok=True)

    # ── A. Cleaned datasets ───────────────────────────────────────────────────
    print("[CSV] Saving cleaned datasets …")

    # Region dataset — cleaned and imputed
    df_region.to_csv(f"{csv_dir}/01_region_cleaned.csv", index=False)
    print(f"  → 01_region_cleaned.csv  ({len(df_region):,} rows)")

    if config.GRANULARITY == "state":
        # Aggregated station data (state × date × station_type)
        df_station_agg.to_csv(f"{csv_dir}/02_station_aggregated.csv", index=False)
        print(f"  → 02_station_aggregated.csv  ({len(df_station_agg):,} rows)")

        # State-daily wide table (one row per state × date, with source-mix ratios)
        df_state_daily.to_csv(f"{csv_dir}/03_state_daily_wide.csv", index=False)
        print(f"  → 03_state_daily_wide.csv  ({len(df_state_daily):,} rows)")

    # ── B. Missing value audit reports ───────────────────────────────────────
    print("\n[CSV] Saving missing value audit reports …")

    # Before cleaning — raw region snapshot (reload just to diff)
    df_region_raw = pd.read_csv(config.REGION_FILE)
    miss_before = impute.audit_missing(df_region_raw, label="silent")
    miss_before.to_csv(f"{csv_dir}/04_missing_report_region_before.csv", index=False)
    print(f"  → 04_missing_report_region_before.csv")

    # After cleaning
    miss_after = impute.audit_missing(df_region, label="silent")
    miss_after.to_csv(f"{csv_dir}/05_missing_report_region_after.csv", index=False)
    print(f"  → 05_missing_report_region_after.csv")

    if config.GRANULARITY == "state":
        # Station sample missing report (from the 10K sample used earlier)
        try:
            df_stn_raw = pd.read_csv(config.STATION_FILE, nrows=50_000)
            miss_stn = impute.audit_missing(df_stn_raw, label="silent")
            miss_stn.to_csv(f"{csv_dir}/06_missing_report_station_sample.csv", index=False)
            print(f"  → 06_missing_report_station_sample.csv  (first 50K rows)")
        except Exception as e:
            print(f"  [SKIP] Station missing report: {e}")

    # ── C. Active-state filter log ────────────────────────────────────────────
    print("\n[CSV] Saving filter log …")
    if config.GRANULARITY == "state":
        # Identify and save the rows that were REMOVED by active-state filter
        df_stn_sample = pd.read_csv(config.STATION_FILE, nrows=50_000,
                                    na_values=["", "NA", "N/A", "-"])
        df_stn_sample.rename(columns={
            "Power Generation Under Todays Actual (UOM:MU(MillionUnits)), Scaling Factor:1": "gen_actual_mu",
            "Power Generation Program For The Day (UOM:MU(MillionUnits)), Scaling Factor:1": "gen_program_mu",
            "Monitored Capacity (UOM:MW(MegaWatt)), Scaling Factor:1": "monitored_cap_mw",
        }, inplace=True)
        removed_mask = (
            (df_stn_sample.get("gen_actual_mu", pd.Series(dtype=float)) < 0) |
            (df_stn_sample.get("monitored_cap_mw", pd.Series(dtype=float)) <= 0) |
            (
                (df_stn_sample.get("gen_actual_mu", pd.Series(dtype=float)) == 0) &
                (df_stn_sample.get("gen_program_mu", pd.Series(dtype=float)) == 0)
            )
        )
        df_stn_sample[removed_mask].to_csv(
            f"{csv_dir}/07_active_filter_removed_rows.csv", index=False)
        print(f"  → 07_active_filter_removed_rows.csv  ({removed_mask.sum():,} rows removed from sample)")

    # ── D. Feature-engineered dataset ────────────────────────────────────────
    print("\n[CSV] Saving feature-engineered dataset …")
    df_feat.to_csv(f"{csv_dir}/08_features_engineered.csv", index=False)
    print(f"  → 08_features_engineered.csv  ({len(df_feat):,} rows, {len(df_feat.columns)} cols)")

    # Feature summary: name, dtype, null count, sample values
    feat_summary = pd.DataFrame({
        "Feature"    : df_feat[feature_cols].columns.tolist(),
        "Dtype"      : [str(df_feat[c].dtype) for c in feature_cols],
        "Null_count" : [int(df_feat[c].isna().sum()) for c in feature_cols],
        "Mean"       : [round(float(df_feat[c].mean()), 4)
                        if pd.api.types.is_numeric_dtype(df_feat[c]) else "—"
                        for c in feature_cols],
        "Std"        : [round(float(df_feat[c].std()), 4)
                        if pd.api.types.is_numeric_dtype(df_feat[c]) else "—"
                        for c in feature_cols],
        "Min"        : [round(float(df_feat[c].min()), 4)
                        if pd.api.types.is_numeric_dtype(df_feat[c]) else "—"
                        for c in feature_cols],
        "Max"        : [round(float(df_feat[c].max()), 4)
                        if pd.api.types.is_numeric_dtype(df_feat[c]) else "—"
                        for c in feature_cols],
    })
    feat_summary.to_csv(f"{csv_dir}/09_feature_summary.csv", index=False)
    print(f"  → 09_feature_summary.csv")

    # ── E. Train / Val / Test splits ─────────────────────────────────────────
    print("\n[CSV] Saving train / val / test splits …")
    df_train.to_csv(f"{csv_dir}/10_train_set.csv", index=False)
    df_val.to_csv(f"{csv_dir}/11_val_set.csv", index=False)
    df_test.to_csv(f"{csv_dir}/12_test_set.csv", index=False)
    print(f"  → 10_train_set.csv   ({len(df_train):,} rows)")
    print(f"  → 11_val_set.csv     ({len(df_val):,} rows)")
    print(f"  → 12_test_set.csv    ({len(df_test):,} rows)")

    # ── Item 7 — Data cleaning summary report ────────────────────────────────
    print("\n[CSV] Saving data cleaning report …")
    viz.save_cleaning_report(cleaning_log, csv_dir)
    print("\n[CSV] Saving model results …")
    df_results.to_csv(f"{csv_dir}/13_model_results.csv")
    group_results.to_csv(f"{csv_dir}/14_group_results.csv")
    print(f"  → 13_model_results.csv")
    print(f"  → 14_group_results.csv")

    pred_out = df_test[["date", group_col, actual_col, program_col]].copy()
    for name, preds in test_preds.items():
        if len(preds) == len(pred_out):
            safe = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
            pred_out[f"pred_{safe}"] = preds
            pred_out[f"error_pct_{safe}"] = (
                np.abs(np.asarray(df_test[actual_col], dtype=np.float64) - preds) /
                np.clip(np.asarray(df_test[actual_col], dtype=np.float64), 1e-3, None) * 100
            ).round(3)
    pred_out.to_csv(f"{csv_dir}/15_test_predictions.csv", index=False)
    print(f"  → 15_test_predictions.csv  ({len(pred_out):,} rows)")

    # DSM summary
    dsm_df = pd.DataFrame([
        {"Metric": "Current deviation (MU)",       "Value": dsm["current_deviation_mu"]},
        {"Metric": "ML-improved deviation (MU)",   "Value": dsm["improved_deviation_mu"]},
        {"Metric": "Reduction (%)",                "Value": dsm["reduction_pct"]},
        {"Metric": "DSM savings (₹ Crore)",        "Value": dsm["savings_crore"]},
        {"Metric": "DSM rate (₹/kWh)",             "Value": config.DSM_RATE_INR_PER_KWH},
    ])
    dsm_df.to_csv(f"{csv_dir}/16_dsm_savings.csv", index=False)
    print(f"  → 16_dsm_savings.csv")

    # SHAP values (if they were generated)
    shap_path = f"{config.OUTPUT_DIR}/shap_values.csv"
    if os.path.exists(shap_path):
        import shutil
        shutil.copy(shap_path, f"{csv_dir}/17_shap_values.csv")
        print(f"  → 17_shap_values.csv")

    # Feature importances (if generated)
    fi_path = f"{config.OUTPUT_DIR}/feature_importance.csv"
    if os.path.exists(fi_path):
        import shutil
        shutil.copy(fi_path, f"{csv_dir}/18_feature_importance.csv")
        print(f"  → 18_feature_importance.csv")

    # ── G. Save trained model pipelines as .pkl ──────────────────────────────
    if config.SAVE_MODELS:
        print("\n[PKL] Saving trained model pipelines …")
        saved_models = models.save_models(pipelines, config.OUTPUT_DIR)

    viz.export_powerbi_excel(
        df_test, test_preds, actual_col, program_col,
        group_col, test_results, dsm, config.OUTPUT_DIR,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # DONE
    # ══════════════════════════════════════════════════════════════════════════
    elapsed = time.time() - t0
    banner("PIPELINE COMPLETE")
    print(f"""
  Best model   : {best_model}
  Test MAPE    : {best_mape:.2f}%
  DSM savings  : ₹{dsm['savings_crore']:,.2f} Crore
  Runtime      : {elapsed / 60:.1f} minutes

  All outputs in → {config.OUTPUT_DIR}/
  ┌─ CSVs  ({csv_dir}/) ───────────────────────────────────────────┐
  │  01_region_cleaned.csv              Cleaned region dataset
  │  02_station_aggregated.csv          Station data aggregated to state×date×type
  │  03_state_daily_wide.csv            State-daily wide table with source-mix ratios
  │  04_missing_report_region_before.csv   Missingness BEFORE cleaning
  │  05_missing_report_region_after.csv    Missingness AFTER cleaning
  │  06_missing_report_station_sample.csv  Station dataset missingness (50K sample)
  │  07_active_filter_removed_rows.csv     Rows removed by active-state filter
  │  08_features_engineered.csv        Full feature-engineered dataset
  │  09_feature_summary.csv            Feature stats (dtype, mean, std, min, max)
  │  10_train_set.csv                  Training split
  │  11_val_set.csv                    Validation split
  │  12_test_set.csv                   Test split
  │  13_model_results.csv              MAPE / RMSE / MAE / R² all models
  │  14_group_results.csv              Per-state / per-region MAPE
  │  15_test_predictions.csv           Actual vs Predicted + error % all models
  │  16_dsm_savings.csv                DSM deviation reduction & ₹ savings
  │  17_shap_values.csv                Mean |SHAP| per feature
  │  18_feature_importance.csv         Tree feature importances
  │  cleaning_report.csv              ★ Item 7: Full data cleaning audit log
  │  diag2_adf_stationarity.csv       ★ Item 2: ADF test results per group
  │  diag5_dm_test.csv                ★ Item 5: Diebold-Mariano test results
  │  diag6_cv_fold_results.csv        ★ Item 6: Per-fold MAPE all models
  ├─ Diagnostic Charts ───────────────────────────────────────────────┤
  │  diag1_acf_pacf.png               ★ Item 1: ACF & PACF plots
  │  diag2_adf_stationarity.png       ★ Item 2: ADF p-values bar chart
  │  diag3_residual_analysis.png      ★ Item 3: 4-panel residual diagnostics
  │  diag4_learning_curves_*.png      ★ Item 4: Training vs validation MAPE
  │  diag5_diebold_mariano.png        ★ Item 5: DM test significance chart
  │  diag6_cv_fold_results.png        ★ Item 6: CV fold MAPE boxplot
  ├─ Model Charts ────────────────────────────────────────────────────┤
  │  model1 → model7  +  shap_beeswarm / shap_bar
  ├─ EDA Charts ──────────────────────────────────────────────────────┤
  │  eda1 → eda11  (generation trend, seasonal, DOW, deviation, etc.)
  ├─ Models (outputs/models/) ────────────────────────────────────────┤
  │  linear_regression_pipeline.pkl    Saved Linear Regression pipeline
  │  ridge_regression_pipeline.pkl     Saved Ridge pipeline
  │  random_forest_pipeline.pkl        Saved Random Forest pipeline
  │  xgboost_pipeline.pkl              Saved XGBoost pipeline
  │  model_manifest.csv                Name / path / size of every saved model
  │  (Load with: models.load_model("XGBoost"))
  ├─ Optuna (outputs/csv/) ───────────────────────────────────────────┤
  │  optuna_xgb_trials.csv             All XGBoost trial results
  │  optuna_rf_trials.csv              All Random Forest trial results
  │  powerbi_dashboard_data.xlsx        3-sheet Power BI workbook
  └───────────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()