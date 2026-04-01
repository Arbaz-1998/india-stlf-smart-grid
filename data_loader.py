# =============================================================================
#  data_loader.py  —  Memory-efficient loading of both datasets
# =============================================================================

import os
import numpy as np
import pandas as pd
from tqdm import tqdm

import config
import impute

# ── Column rename maps ────────────────────────────────────────────────────────

REGION_RENAME = {
    "Calendar Day"                                                                                : "date",
    "Name Of The Region"                                                                          : "region",
    "Year"                                                                                        : "fiscal_year",
    "Month"                                                                                       : "month_label",
    "Monitored Capacity (UOM:MW(MegaWatt)), Scaling Factor:1"                                    : "monitored_cap_mw",
    "Available Capacity (UOM:MW(MegaWatt)), Scaling Factor:1"                                    : "available_cap_mw",
    "Electricity Generation Program For The Current Day (UOM:MU(MillionUnits)), Scaling Factor:1": "gen_program_mu",
    "Actual Electricity Generation For The Current Day (UOM:MU(MillionUnits)), Scaling Factor:1" : "gen_actual_mu",
    "Deviated Electricity Generation (UOM:MU(MillionUnits)), Scaling Factor:1"                   : "deviation_day_mu",
    "Electricity Generation Program Up To The Current Date (UOM:MU(MillionUnits)), Scaling Factor:1" : "cum_program_mu",
    "Actual Electricity Generation Up To The Current Date (UOM:MU(MillionUnits)), Scaling Factor:1"  : "cum_actual_mu",
    "Deviated Electricity Generation Up To The Current Date (UOM:MU(MillionUnits)), Scaling Factor:1": "cum_deviation_mu",
    "Percentage Of Deviated Electricity Generation Up To The Current Date (UOM:MU(MillionUnits)), Scaling Factor:1": "deviation_pct",
}

STATION_RENAME = {
    "Calendar Day"                                                                              : "date",
    "State Name"                                                                                : "state",
    "Regions"                                                                                   : "region",
    "Power Stations"                                                                            : "station",
    "Type Of Stations"                                                                          : "station_type",
    "Sector"                                                                                    : "sector",
    "Type Of Outage"                                                                            : "outage_type",
    "Monitored Capacity (UOM:MW(MegaWatt)), Scaling Factor:1"                                  : "monitored_cap_mw",
    "Power Generation Program For The Day (UOM:MU(MillionUnits)), Scaling Factor:1"            : "gen_program_mu",
    "Power Generation Under Todays Actual (UOM:MU(MillionUnits)), Scaling Factor:1"            : "gen_actual_mu",
    "Power Generation Under Till Date Program (UOM:MU(MillionUnits)), Scaling Factor:1"        : "cum_program_mu",
    "Power Generation Under Till Date Actual (UOM:MU(MillionUnits)), Scaling Factor:1"         : "cum_actual_mu",
    "Coal Stock (UOM:Number), Scaling Factor:1"                                                : "coal_stock",
    "Capacity Under Outage (UOM:MW(MegaWatt)), Scaling Factor:1"                              : "outage_cap_mw",
}

STATION_TYPE_MAP = {
    "THERMAL"   : "thermal",
    "THER (GT)" : "thermal_gt",
    "THER (DG)" : "thermal_dg",
    "HYDRO"     : "hydro",
    "NUCLEAR"   : "nuclear",
}

FLOAT_COLS_REGION = [
    "monitored_cap_mw", "available_cap_mw", "gen_program_mu", "gen_actual_mu",
    "deviation_day_mu", "cum_program_mu", "cum_actual_mu",
    "cum_deviation_mu", "deviation_pct",
]


def _downcast(df: pd.DataFrame, float_cols: list) -> pd.DataFrame:
    """Cast float cols to float32 and string cols to category to save RAM."""
    if config.USE_FLOAT32:
        for col in float_cols:
            if col in df.columns:
                df[col] = df[col].astype("float32")
    for col in df.select_dtypes("object").columns:
        if col != "date":
            df[col] = df[col].astype("category")
    return df


# ── Region dataset ─────────────────────────────────────────────────────────────

def load_region_data() -> pd.DataFrame:
    """
    Load the full region-level dataset (15 000 rows, 5 CEA regions, 2017–2026).
    Applies active-state filtering and imputation before returning.
    """
    print("[DATA] Loading region-level dataset …")
    df = pd.read_csv(config.REGION_FILE)
    df.rename(columns=REGION_RENAME, inplace=True)
    df["date"] = pd.to_datetime(df["date"])
    df = _downcast(df, FLOAT_COLS_REGION)
    df.sort_values("date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"       {len(df):,} rows  |  {df['date'].min().date()} → {df['date'].max().date()}")

    df = impute.filter_active_states(df, "gen_actual_mu", "gen_program_mu", "monitored_cap_mw")
    df = impute.impute_region(df)
    return df


# ── Station dataset (chunked) ──────────────────────────────────────────────────

def load_station_data_chunked() -> pd.DataFrame:
    """
    Load the 1.7 M row station-level CSV in chunks of CHUNK_SIZE rows.

    Each chunk is immediately aggregated to state × date × station_type level,
    reducing ~1.7 M rows to ~50–100 K rows before any further processing.
    This keeps peak RAM usage well under 4 GB even on a 250 MB CSV.
    """
    print("[DATA] Loading station-level dataset in chunks …")
    fpath = config.STATION_FILE
    print(f"       File: {fpath}  ({os.path.getsize(fpath)/1e6:.0f} MB)"
          f"  |  chunk size: {config.CHUNK_SIZE:,}")

    chunks      = []
    total_rows  = 0
    reader      = pd.read_csv(
        fpath, chunksize=config.CHUNK_SIZE,
        low_memory=True, na_values=["", "NA", "N/A", "-"],
    )

    for chunk in tqdm(reader, desc="       Chunks", unit="chunk"):
        chunk.rename(columns=STATION_RENAME, inplace=True)

        # Parse and drop rows with missing keys
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce")
        chunk.dropna(subset=["date", "state", "region"], inplace=True)

        # Normalise station_type
        chunk["station_type"] = (
            chunk["station_type"]
            .astype(str).str.strip().str.upper()
            .map(STATION_TYPE_MAP)
            .fillna("other")
        )

        # Missing value handling (per-chunk)
        chunk = impute.impute_station_chunk(chunk)
        chunk = impute.filter_active_states(
            chunk, "gen_actual_mu", "gen_program_mu", "monitored_cap_mw"
        )

        # Aggregate immediately to shrink chunk in memory
        agg = (
            chunk
            .groupby(["state", "region", "date", "station_type"], observed=True)
            .agg(
                monitored_cap_mw=("monitored_cap_mw", "sum"),
                gen_program_mu  =("gen_program_mu",   "sum"),
                gen_actual_mu   =("gen_actual_mu",    "sum"),
                outage_cap_mw   =("outage_cap_mw",    "sum"),
                coal_stock_mean =("coal_stock",       "mean"),
                n_units         =("station",          "count"),
            )
            .reset_index()
        )

        if config.USE_FLOAT32:
            for col in ["monitored_cap_mw", "gen_program_mu", "gen_actual_mu",
                        "outage_cap_mw", "coal_stock_mean"]:
                agg[col] = agg[col].astype("float32")

        total_rows += len(chunk)
        chunks.append(agg)

    print(f"       Total rows processed: {total_rows:,}")

    # Re-aggregate after concat (some state-date combos may span chunk boundaries)
    df = pd.concat(chunks, ignore_index=True)
    df = (
        df
        .groupby(["state", "region", "date", "station_type"], observed=True)
        .agg(
            monitored_cap_mw=("monitored_cap_mw", "sum"),
            gen_program_mu  =("gen_program_mu",   "sum"),
            gen_actual_mu   =("gen_actual_mu",    "sum"),
            outage_cap_mw   =("outage_cap_mw",    "sum"),
            coal_stock_mean =("coal_stock_mean",  "mean"),
            n_units         =("n_units",          "sum"),
        )
        .reset_index()
    )

    print(f"       After aggregation: {len(df):,} rows"
          f"  |  {df['date'].min().date()} → {df['date'].max().date()}")
    return df


# ── State-daily pivot ──────────────────────────────────────────────────────────

def build_state_daily(df_station: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot the station_type dimension to create one row per state × date.
    Adds source-mix ratio features and outage ratio.
    Applies post-aggregation imputation before returning.
    """
    print("[DATA] Pivoting to state × date wide format …")

    # Totals across all station types per state-date
    totals = (
        df_station
        .groupby(["state", "region", "date"], observed=True)
        .agg(
            total_monitored_mw=("monitored_cap_mw", "sum"),
            total_gen_program =("gen_program_mu",   "sum"),
            total_gen_actual  =("gen_actual_mu",    "sum"),
            total_outage_mw   =("outage_cap_mw",    "sum"),
            coal_stock_mean   =("coal_stock_mean",  "mean"),
            n_units           =("n_units",          "sum"),
        )
        .reset_index()
    )

    # Capacity by station type → wide columns  (cap_thermal, cap_hydro, …)
    cap_by_type = (
        df_station
        .groupby(["state", "date", "station_type"], observed=True)["monitored_cap_mw"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    cap_by_type.columns.name = None
    cap_by_type.columns = (
        ["state", "date"] +
        [f"cap_{c}" for c in cap_by_type.columns[2:]]
    )

    df = totals.merge(cap_by_type, on=["state", "date"], how="left")

    # Source-mix ratios
    denom = df["total_monitored_mw"].replace(0, np.nan)
    for src in ["thermal", "hydro", "nuclear", "thermal_gt", "thermal_dg", "other"]:
        col = f"cap_{src}"
        if col in df.columns:
            df[f"share_{src}"] = (df[col] / denom).fillna(0).astype("float32")

    df["outage_ratio"]   = (df["total_outage_mw"] / denom).fillna(0).astype("float32")
    df["coal_available"] = (~df["coal_stock_mean"].isna()).astype("int8")
    df["deviation_mu"]   = (df["total_gen_actual"] - df["total_gen_program"]).astype("float32")

    # Normalise region string so it joins cleanly with region dataset
    df["region"] = df["region"].astype(str).str.upper().str.strip()

    df.sort_values(["state", "date"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"       {len(df):,} rows  |  {df['state'].nunique()} states")

    df = impute.impute_state_daily(df)
    return df
