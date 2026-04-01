# =============================================================================
#  config.py  —  All settings. Edit this file before running main.py
# =============================================================================

# ── FILE PATHS ────────────────────────────────────────────────────────────────
# Station-level CSV 
STATION_FILE = "{STATION_FILE}"

# Region-level CSV
REGION_FILE  = "{REGION_FILE}"

# All outputs (charts, CSVs, Excel) go here
OUTPUT_DIR   = "{OUTPUTS_DIR}"

# ── MODELLING SETTINGS ────────────────────────────────────────────────────────
# "region"  → 5 CEA regions   (uses region dataset only, runs in ~2 min)
# "state"   → 35 states        (aggregates 1.7M station dataset, recommended)
GRANULARITY = "state"

# Chronological split ratios — must sum to 1.0
TRAIN_RATIO = 0.70   # approx 2017–2022
VAL_RATIO   = 0.15   # approx 2023
TEST_RATIO  = 0.15   # approx 2024–2025

# TimeSeriesSplit folds for cross-validation
CV_FOLDS = 5

# ── MODEL SWITCHES ────────────────────────────────────────────────────────────
RUN_LINEAR  = True    # Linear Regression (interpretable baseline)
RUN_RIDGE   = True    # Ridge Regression  (regularised baseline)
RUN_RF      = True    # Random Forest
RUN_XGBOOST = True    # XGBoost (primary model — pip install xgboost)
RUN_LSTM    = False   # LSTM (set True only after: pip install tensorflow)

# Run GridSearchCV hyperparameter tuning (adds ~20–40 min runtime)
RUN_HYPERPARAMETER_SEARCH = False

# Run Optuna hyperparameter tuning (recommended over GridSearchCV — smarter search)
# Requires: pip install optuna
# Set RUN_HYPERPARAMETER_SEARCH = False when using Optuna to avoid running both
RUN_OPTUNA         = False   # set True to enable
OPTUNA_N_TRIALS    = 50      # number of trials per model (higher = better but slower)
OPTUNA_TIMEOUT_SEC = 300     # max seconds per model (None = no limit)
OPTUNA_DIRECTION   = "minimize"   # minimise MAPE

# ── MODEL PERSISTENCE ─────────────────────────────────────────────────────────
# Save every trained model as a .pkl file in outputs/models/
SAVE_MODELS = True
MODELS_DIR  = "{MODELS_DIR}"

# ── XGBOOST HYPERPARAMETER GRID (used if RUN_HYPERPARAMETER_SEARCH=True) ─────
XGB_PARAM_GRID = {
    "model__learning_rate"    : [0.01, 0.05, 0.10],
    "model__max_depth"        : [3, 5, 7],
    "model__n_estimators"     : [100, 200, 300],
    "model__subsample"        : [0.8],
    "model__colsample_bytree" : [0.8],
}

# ── RANDOM FOREST HYPERPARAMETER GRID ────────────────────────────────────────
RF_PARAM_GRID = {
    "model__n_estimators" : [100, 200, 300],
    "model__max_features" : ["sqrt", "log2"],
    "model__max_depth"    : [8, 12, None],
}

# ── MEMORY MANAGEMENT ─────────────────────────────────────────────────────────
# Rows per chunk when reading the 1.7M station CSV (tune down if RAM < 8 GB)
CHUNK_SIZE  = 200_000

# Cast floats to float32 to halve memory usage
USE_FLOAT32 = True

# ── DSM PENALTY PROXY (CERC 2024) ─────────────────────────────────────────────
# Conservative flat rate ₹/kWh — actual is frequency-linked (0.25–1.50 ₹/kWh)
DSM_RATE_INR_PER_KWH = 0.50

# ── MAPE FILTERING ────────────────────────────────────────────────────────────
# States / regions whose mean actual generation is below this threshold are
# excluded from the headline MAPE. They are still modelled and reported in the
# per-group table but flagged as "micro-state" so they don't distort the KPI.
# Rationale: MAPE is unstable when the denominator (actual generation) is near
# zero — a 0.05 MU error on a 0.33 MU state = 15% MAPE regardless of model quality.
# Set to 0.0 to disable filtering (include all groups).
MIN_GENERATION_MU_FOR_MAPE = 5.0

# ── SHAP ANALYSIS ─────────────────────────────────────────────────────────────
RUN_SHAP         = True    # requires: pip install shap
SHAP_SAMPLE_SIZE = 500     # rows sampled from test set for SHAP (speed vs accuracy)

# ── LSTM SETTINGS (only if RUN_LSTM = True) ───────────────────────────────────
LSTM_LOOKBACK = 30    # days of history fed into each sequence
LSTM_EPOCHS   = 50
LSTM_BATCH    = 64
LSTM_UNITS    = 64