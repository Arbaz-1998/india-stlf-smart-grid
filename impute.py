# =============================================================================
#  impute.py  —  Missing value handling  (updated per null analysis)
#
#  Station Dataset (1.7M rows) — strategy per column:
#  ─────────────────────────────────────────────────────────────────────────────
#  Unit Number          → not imputed  (identifier only, used for count agg)
#  Sector               → mode per station first, fallback mode per region
#  Type Of Outage       → not imputed  (90.8% missing → only outage_ratio used)
#  Outage Date          → not used
#  Expected Date        → not used
#  Monitored Capacity   → ffill within station (max 3d), then median per station,
#                         then median per station type
#  Gen / Cum cols       → ffill within station (max 3d), then drop remaining 263
#  Capacity Under Outage→ fill 0.0  (missing = no outage)
#  Coal Stock           → DROP median imputation entirely
#                         keep ONLY binary coal_available flag (1=reported, 0=not)
#
#  Region Dataset (15K rows) — zero nulls, no imputation needed.
# =============================================================================

import numpy as np
import pandas as pd


# ── 1. Missing value audit ────────────────────────────────────────────────────

def audit_missing(df: pd.DataFrame, label: str = "") -> pd.DataFrame:
    """
    Print and return a full missingness report for every column with nulls.
    Call before and after cleaning for a dissertation paper-trail.
    """
    total = len(df)
    rows  = []
    for col in df.columns:
        n_miss = df[col].isna().sum()
        if n_miss == 0:
            continue
        rows.append({
            "Column"     : col,
            "Missing (n)": int(n_miss),
            "Missing (%)": round(n_miss / total * 100, 2),
            "Dtype"      : str(df[col].dtype),
        })
    report = pd.DataFrame(rows)
    if not report.empty:
        report = report.sort_values("Missing (%)", ascending=False)

    tag = f"[{label}] " if label else ""
    print(f"\n{tag}Missing Value Audit  ({total:,} rows total)")
    print("─" * 55)
    if report.empty:
        print("  ✓ No missing values.")
    else:
        print(report.to_string(index=False))
    print()
    return report


# ── 2. Active-state filtering ─────────────────────────────────────────────────

def filter_active_states(df: pd.DataFrame,
                          actual_col: str,
                          program_col: str,
                          cap_col: str) -> pd.DataFrame:
    """
    Remove records representing offline / uncommissioned / erroneous units.

    Rules:
      1. Negative generation values        → data entry error
      2. Zero monitored capacity           → unit not yet commissioned
      3. Both programme AND actual are 0   → reporting gap (not a real zero-
         with zero capacity                   dispatch, which would have cap > 0)
    """
    before = len(df)

    if actual_col in df.columns:
        df = df[df[actual_col] >= 0]

    if cap_col in df.columns:
        df = df[df[cap_col] > 0]

    if actual_col in df.columns and program_col in df.columns:
        both_zero = (df[actual_col] == 0) & (df[program_col] == 0)
        df = df[~both_zero]

    removed = before - len(df)
    print(f"[FILTER] Active-state filter removed {removed:,} rows "
          f"({removed / before * 100:.1f}%)  —  {len(df):,} rows remain")
    return df.reset_index(drop=True)


# ── 3. Region-level imputation ────────────────────────────────────────────────

def impute_region(df: pd.DataFrame) -> pd.DataFrame:
    """
    Region dataset has ZERO nulls — this function just validates and returns.
    Kept for symmetry and to produce the audit log.
    """
    df = df.copy()
    audit_missing(df, label="Region — validation")
    return df


# ── 4. Station-level imputation (per chunk) ───────────────────────────────────

def impute_station_chunk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applied inside each chunk while the 1.7M CSV is being streamed.

    Column strategies
    ─────────────────
    coal_stock           → DROP any numeric imputation entirely.
                           Create binary coal_available flag (1 = value present).
                           Non-thermal rows: coal concept is meaningless, leave NaN.

    monitored_cap_mw     → ffill within station (max 3 days), then median per
                           station, then median per station type.

    gen_* / cum_* cols   → ffill within station (max 3 days).
                           Remaining 263 NaNs dropped post-aggregation.

    outage_cap_mw        → fill 0.0 (missing = no outage capacity)

    sector               → clean mis-entered outage labels first,
                           then mode per station, fallback mode per region.
    """

    # ── Coal stock → binary flag only, no median fill ────────────────────────
    if "coal_stock" in df.columns:
        # Flag must be created BEFORE any imputation so it reflects raw reporting
        df["coal_available"] = (~df["coal_stock"].isna()).astype("int8")
        # Do NOT fill coal_stock with median — leave NaN for non-reporters
        # (SimpleImputer in models.py will handle any residual NaN at model time)

    # ── Monitored capacity ────────────────────────────────────────────────────
    if "monitored_cap_mw" in df.columns and "station" in df.columns:
        # ffill within station (capacity is stable; gaps are reporting omissions)
        df["monitored_cap_mw"] = (
            df.groupby("station", observed=True)["monitored_cap_mw"]
            .transform(lambda s: s.ffill(limit=3).bfill(limit=3))
        )
        # Fallback: median per individual station
        station_med = df.groupby("station", observed=True)["monitored_cap_mw"].transform("median")
        df["monitored_cap_mw"] = df["monitored_cap_mw"].fillna(station_med)
        # Final fallback: median per station type
        type_med = df.groupby("station_type", observed=True)["monitored_cap_mw"].transform("median")
        df["monitored_cap_mw"] = df["monitored_cap_mw"].fillna(type_med)
        df["monitored_cap_mw"] = df["monitored_cap_mw"].fillna(df["monitored_cap_mw"].median())

    # ── Generation / cumulative columns → ffill only (don't fill with 0) ─────
    for col in ["gen_program_mu", "gen_actual_mu", "cum_program_mu", "cum_actual_mu"]:
        if col in df.columns and "station" in df.columns:
            df[col] = (
                df.groupby("station", observed=True)[col]
                .transform(lambda s: s.ffill(limit=3))
            )
        # Remaining NaNs (~263 globally) will be dropped after aggregation

    # ── Outage capacity ───────────────────────────────────────────────────────
    if "outage_cap_mw" in df.columns:
        df["outage_cap_mw"] = df["outage_cap_mw"].fillna(0.0)

    # ── Sector ────────────────────────────────────────────────────────────────
    if "sector" in df.columns:
        df["sector"] = df["sector"].astype(str).str.strip()

        # Remove outage-type labels mis-entered into the sector column
        outage_labels = {
            "PLANNED OUTAGE", "LONG DURATION OUTAGE",
            "SHORT DURATION OUTAGE", "UNIT SYNCHRONISED", "NAN", "nan",
        }
        df.loc[df["sector"].isin(outage_labels), "sector"] = np.nan

        # Mode per individual station first (sector is fixed per station)
        if "station" in df.columns:
            station_mode = (
                df.groupby("station", observed=True)["sector"]
                .transform(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
            )
            df["sector"] = df["sector"].fillna(station_mode)

        # Fallback: mode per region
        if "region" in df.columns:
            region_mode = (
                df.groupby("region", observed=True)["sector"]
                .transform(lambda s: s.mode().iloc[0] if not s.mode().empty else "UNKNOWN")
            )
            df["sector"] = df["sector"].fillna(region_mode)

        df["sector"] = df["sector"].fillna("UNKNOWN")

    return df


# ── 5. State-daily imputation (post-aggregation) ──────────────────────────────

def impute_state_daily(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applied after station data is aggregated to state × day wide format.

    At this level nulls arise from:
      (a) A state having no records for a particular day (sparse dates)
      (b) coal_stock_mean being NaN for states with no thermal stations

    Strategies
    ──────────
    Numeric total/capacity cols  → ffill/bfill within state (≤3 days),
                                   then median per state, then 0
    cap_* / share_*              → 0.0  (no stations of that type = 0 share)
    outage_ratio                 → 0.0
    coal_stock_mean              → left as NaN (coal_available flag is used instead)
    coal_available               → recomputed from whether coal_stock_mean > 0
    """
    df = df.copy()
    audit_missing(df, label="State-daily — BEFORE")

    NUMERIC_COLS = [
        "total_monitored_mw", "total_gen_program", "total_gen_actual",
        "total_outage_mw", "n_units",
    ]

    for col in NUMERIC_COLS:
        if col not in df.columns:
            continue
        df[col] = df.groupby("state", observed=True)[col].transform(
            lambda s: s.ffill(limit=3).bfill(limit=3)
        )
        state_med = df.groupby("state", observed=True)[col].transform("median")
        df[col]   = df[col].fillna(state_med).fillna(0.0)

    # Source-share and capacity-by-type → 0 where missing (no stations of that type)
    for col in df.columns:
        if col.startswith("cap_") or col.startswith("share_"):
            df[col] = df[col].fillna(0.0)

    if "outage_ratio" in df.columns:
        df["outage_ratio"] = df["outage_ratio"].fillna(0.0)

    # coal_stock_mean: do NOT impute — leave NaN for states with no thermal data
    # coal_available: 1 if coal was reported for any thermal unit that day, else 0
    if "coal_available" in df.columns:
        df["coal_available"] = (
            df.get("coal_stock_mean", pd.Series(np.nan, index=df.index))
            .notna()
            .astype("int8")
        )

    audit_missing(df, label="State-daily — AFTER")
    return df