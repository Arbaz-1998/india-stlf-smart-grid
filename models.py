# =============================================================================
#  models.py  —  Model definitions, training, evaluation, SHAP, LSTM
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.linear_model    import LinearRegression, Ridge
from sklearn.ensemble        import RandomForestRegressor, GradientBoostingRegressor
from sklearn.compose         import ColumnTransformer
from sklearn.pipeline        import Pipeline
from sklearn.preprocessing   import StandardScaler, OneHotEncoder
from sklearn.impute          import SimpleImputer
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics         import (mean_absolute_percentage_error,
                                     mean_squared_error, r2_score)

import config

# ── Optional: XGBoost ─────────────────────────────────────────────────────────
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print("[WARN] xgboost not found → using GradientBoostingRegressor as stand-in.")
    print("       Install with:  pip install xgboost")

# ── Optional: TensorFlow / Keras (LSTM) ───────────────────────────────────────
TF_AVAILABLE = False
if config.RUN_LSTM:
    try:
        import tensorflow as tf  # type: ignore[import-untyped]
        TF_AVAILABLE = True
    except ImportError:
        print("[WARN] tensorflow not installed → LSTM will be skipped.")
        print("       Install with:  pip install tensorflow")


# ── Metrics helper ────────────────────────────────────────────────────────────

def evaluate_predictions(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          label: str = "",
                          min_actual_mu: float = 0.0) -> dict:
    """
    Compute MAPE, RMSE, MAE, R² for a set of predictions.

    Parameters
    ----------
    y_true        : actual values
    y_pred        : predicted values
    label         : model name (for the returned dict)
    min_actual_mu : rows where y_true < this threshold are excluded from MAPE
                    (prevents near-zero denominators inflating the metric).
                    Set via config.MIN_GENERATION_MU_FOR_MAPE.
                    RMSE, MAE, R² always use the full set.
    """
    # MAPE: exclude zeros AND micro-generation rows
    mape_mask = (y_true != 0) & (y_true >= min_actual_mu)
    n_excluded = int((y_true != 0).sum() - mape_mask.sum())

    if mape_mask.sum() == 0:
        mape = float("nan")
    else:
        mape = mean_absolute_percentage_error(
            y_true[mape_mask], y_pred[mape_mask]) * 100

    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    r2   = float(r2_score(y_true, y_pred))

    result = {
        "Model"           : label,
        "MAPE (%)"        : round(mape, 3),
        "RMSE (MU)"       : round(rmse, 3),
        "MAE (MU)"        : round(mae,  3),
        "R²"              : round(r2,   4),
        "MAPE Rows Used"  : int(mape_mask.sum()),
        "MAPE Rows Excl." : n_excluded,
    }
    return result


# ── Preprocessor ─────────────────────────────────────────────────────────────

def build_preprocessor(feature_cols: list) -> ColumnTransformer:
    """
    Numeric  : median imputation → StandardScaler
    Categorical: most-frequent imputation → OneHotEncoder

    SimpleImputer handles residual NaNs in lag/rolling features at series
    boundaries, making every model NaN-safe without dropping rows.
    Fitted on training data only — no leakage.
    """
    cat_cols = [c for c in feature_cols if c in ("region", "state")]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )


# ── Individual model builders ─────────────────────────────────────────────────

def _make_linear(pre): return Pipeline([("pre", pre), ("model", LinearRegression())])
def _make_ridge(pre):  return Pipeline([("pre", pre), ("model", Ridge(alpha=1.0))])

def _make_rf(pre):
    return Pipeline([("pre", pre),
                     ("model", RandomForestRegressor(
                         n_estimators=200, max_depth=12,
                         min_samples_leaf=4, max_features="sqrt",
                         n_jobs=-1, random_state=42))])

def _make_xgb(pre):
    from sklearn.base import BaseEstimator
    estimator: BaseEstimator
    if XGB_AVAILABLE:
        import xgboost as xgb_local
        estimator = xgb_local.XGBRegressor(
            learning_rate=0.05, max_depth=5, n_estimators=200,
            subsample=0.8, colsample_bytree=0.8,
            tree_method="hist",         # fastest CPU training
            device="cpu",               # change to "cuda" for GPU
            objective="reg:squarederror",
            random_state=42, verbosity=0,
        )
    else:
        estimator = GradientBoostingRegressor(
            learning_rate=0.05, max_depth=5, n_estimators=200,
            subsample=0.8, min_samples_leaf=4, random_state=42,
        )
    return Pipeline([("pre", pre), ("model", estimator)])


# ── Cross-validation helper ───────────────────────────────────────────────────

def _cv_mape(pipe: Pipeline,
             X: pd.DataFrame,
             y: np.ndarray,
             tscv: TimeSeriesSplit) -> np.ndarray:
    """Manual TimeSeriesSplit MAPE — preprocessor refitted each fold."""
    scores = []
    for tr_idx, va_idx in tscv.split(X):
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        preds = pipe.predict(X.iloc[va_idx])
        mask  = y[va_idx] != 0
        scores.append(
            mean_absolute_percentage_error(y[va_idx][mask], preds[mask]) * 100
        )
    return np.array(scores)


# ── Optuna tuning ─────────────────────────────────────────────────────────────

def _optuna_tune_xgb(X_train: pd.DataFrame, y_train: np.ndarray,
                     feature_cols: list) -> Pipeline:
    """
    Optuna Bayesian optimisation for XGBoost.
    Searches a wide continuous space — far more efficient than GridSearchCV.
    Uses 3-fold TimeSeriesSplit on the training set to evaluate each trial.
    """
    try:
        import optuna  # type: ignore[import-untyped]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("[OPTUNA] Install with:  pip install optuna")
        print("         Falling back to default XGBoost params.")
        return _make_xgb(build_preprocessor(feature_cols))

    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial):  # type: ignore[no-untyped-def]
        params = {
            "learning_rate"   : trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            "max_depth"       : trial.suggest_int("max_depth", 3, 10),
            "n_estimators"    : trial.suggest_int("n_estimators", 50, 500),
            "subsample"       : trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha"       : trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda"      : trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        fold_mapes = []
        for tr_idx, va_idx in tscv.split(X_train):
            pre  = build_preprocessor(feature_cols)
            if XGB_AVAILABLE:
                import xgboost as xgb_local
                mdl = xgb_local.XGBRegressor(
                    **params, tree_method="hist", device="cpu",
                    objective="reg:squarederror", random_state=42, verbosity=0,
                )
            else:
                mdl = GradientBoostingRegressor(
                    learning_rate=params["learning_rate"],
                    max_depth=params["max_depth"],
                    n_estimators=params["n_estimators"],
                    subsample=params["subsample"],
                    random_state=42,
                )
            pipe = Pipeline([("pre", pre), ("model", mdl)])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            preds  = pipe.predict(X_train.iloc[va_idx])
            mask   = y_train[va_idx] != 0
            fold_mapes.append(
                mean_absolute_percentage_error(
                    y_train[va_idx][mask], preds[mask]) * 100
            )
        return float(np.mean(fold_mapes))

    study = optuna.create_study(direction=config.OPTUNA_DIRECTION)
    study.optimize(objective,
                   n_trials=config.OPTUNA_N_TRIALS,
                   timeout=config.OPTUNA_TIMEOUT_SEC,
                   show_progress_bar=False)

    best = study.best_params
    print(f"    Optuna best params (XGBoost): {best}")
    print(f"    Best trial MAPE: {study.best_value:.2f}%  "
          f"({len(study.trials)} trials)")

    pre = build_preprocessor(feature_cols)
    if XGB_AVAILABLE:
        import xgboost as xgb_local
        mdl = xgb_local.XGBRegressor(
            learning_rate    =best["learning_rate"],
            max_depth        =best["max_depth"],
            n_estimators     =best["n_estimators"],
            subsample        =best["subsample"],
            colsample_bytree =best["colsample_bytree"],
            min_child_weight =best["min_child_weight"],
            reg_alpha        =best["reg_alpha"],
            reg_lambda       =best["reg_lambda"],
            tree_method="hist", device="cpu",
            objective="reg:squarederror", random_state=42, verbosity=0,
        )
    else:
        mdl = GradientBoostingRegressor(
            learning_rate=best["learning_rate"],
            max_depth=best["max_depth"],
            n_estimators=best["n_estimators"],
            subsample=best["subsample"],
            random_state=42,
        )
    best_pipe = Pipeline([("pre", build_preprocessor(feature_cols)), ("model", mdl)])
    best_pipe.fit(X_train, y_train)

    # Save Optuna study results
    try:
        import os
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        trials_df = study.trials_dataframe()
        trials_df.to_csv(
            f"{config.OUTPUT_DIR}/csv/optuna_xgb_trials.csv", index=False)
        print(f"    → optuna_xgb_trials.csv  ({len(trials_df)} trials saved)")
    except Exception as e:
        print(f"    [WARN] Could not save Optuna trials: {e}")

    return best_pipe


def _optuna_tune_rf(X_train: pd.DataFrame, y_train: np.ndarray,
                    feature_cols: list) -> Pipeline:
    """Optuna Bayesian optimisation for Random Forest."""
    try:
        import optuna  # type: ignore[import-untyped]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except ImportError:
        print("[OPTUNA] Install with:  pip install optuna")
        return _make_rf(build_preprocessor(feature_cols))

    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial):  # type: ignore[no-untyped-def]
        params = {
            "n_estimators"   : trial.suggest_int("n_estimators", 50, 400),
            "max_depth"      : trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features"   : trial.suggest_categorical(
                                   "max_features", ["sqrt", "log2", 0.5, 0.8]),
        }
        fold_mapes = []
        for tr_idx, va_idx in tscv.split(X_train):
            pre  = build_preprocessor(feature_cols)
            mdl  = RandomForestRegressor(**params, n_jobs=-1, random_state=42)
            pipe = Pipeline([("pre", pre), ("model", mdl)])
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            preds = pipe.predict(X_train.iloc[va_idx])
            mask  = y_train[va_idx] != 0
            fold_mapes.append(
                mean_absolute_percentage_error(
                    y_train[va_idx][mask], preds[mask]) * 100
            )
        return float(np.mean(fold_mapes))

    study = optuna.create_study(direction=config.OPTUNA_DIRECTION)
    study.optimize(objective,
                   n_trials=config.OPTUNA_N_TRIALS,
                   timeout=config.OPTUNA_TIMEOUT_SEC,
                   show_progress_bar=False)

    best = study.best_params
    print(f"    Optuna best params (Random Forest): {best}")
    print(f"    Best trial MAPE: {study.best_value:.2f}%  "
          f"({len(study.trials)} trials)")

    mdl = RandomForestRegressor(
        n_estimators    =best["n_estimators"],
        max_depth       =best["max_depth"],
        min_samples_leaf=best["min_samples_leaf"],
        max_features    =best["max_features"],
        n_jobs=-1, random_state=42,
    )
    best_pipe = Pipeline([("pre", build_preprocessor(feature_cols)), ("model", mdl)])
    best_pipe.fit(X_train, y_train)

    try:
        import os
        trials_df = study.trials_dataframe()
        trials_df.to_csv(
            f"{config.OUTPUT_DIR}/csv/optuna_rf_trials.csv", index=False)
        print(f"    → optuna_rf_trials.csv  ({len(trials_df)} trials saved)")
    except Exception as e:
        print(f"    [WARN] Could not save Optuna trials: {e}")

    return best_pipe


# ── Model persistence (pkl) ───────────────────────────────────────────────────

def save_models(pipelines: dict, output_dir: str) -> dict:
    """
    Serialise every fitted pipeline to a .pkl file using joblib.
    joblib is preferred over pickle for sklearn pipelines — handles numpy arrays
    more efficiently and is safer for large objects.

    Returns dict mapping {model_name: file_path}.
    """
    import joblib, os
    models_dir = config.MODELS_DIR
    os.makedirs(models_dir, exist_ok=True)

    saved: dict = {}
    for name, pipe in pipelines.items():
        safe  = name.replace(" ", "_").replace("(", "").replace(")", "").lower()
        fpath = f"{models_dir}/{safe}_pipeline.pkl"
        joblib.dump(pipe, fpath)
        size_mb = os.path.getsize(fpath) / (1024 ** 2)
        print(f"  → {safe}_pipeline.pkl  ({size_mb:.1f} MB)")
        saved[name] = fpath

    # Also save a manifest CSV
    manifest = pd.DataFrame([
        {"Model": k, "File": v, "Size_MB": round(os.path.getsize(v) / 1024**2, 2)}
        for k, v in saved.items()
    ])
    manifest.to_csv(f"{models_dir}/model_manifest.csv", index=False)
    print(f"  → model_manifest.csv")
    return saved


def load_model(model_name: str) -> "object":
    """
    Load a previously saved model pipeline by name.

    Usage
    ─────
    pipe = load_model("XGBoost")
    predictions = pipe.predict(X_new)
    """
    import joblib
    safe  = model_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
    fpath = f"{config.MODELS_DIR}/{safe}_pipeline.pkl"
    if not __import__("os").path.exists(fpath):
        raise FileNotFoundError(
            f"No saved model found at {fpath}. "
            f"Run the pipeline with SAVE_MODELS=True first."
        )
    pipe = joblib.load(fpath)
    print(f"[LOAD] Loaded {model_name} from {fpath}")
    return pipe


# ── Main training entry point ──────────────────────────────────────────────────

def build_and_train_models(
    X_train: pd.DataFrame, y_train: np.ndarray,
    X_val:   pd.DataFrame, y_val:   np.ndarray,
    X_test:  pd.DataFrame, y_test:  np.ndarray,
    feature_cols: list,
) -> tuple[dict, dict, dict, dict, dict]:
    """
    Train all enabled models.

    Returns
    -------
    pipelines        : {name: fitted sklearn Pipeline}
    val_results      : {name: metrics dict}
    test_results     : {name: metrics dict}
    test_predictions : {name: np.ndarray}
    cv_results       : {name: np.ndarray of per-fold MAPE scores}
    """
    def fresh_pre(): return build_preprocessor(feature_cols)

    registry = {}
    if config.RUN_LINEAR:  registry["Linear Regression"] = _make_linear(fresh_pre())
    if config.RUN_RIDGE:   registry["Ridge Regression"]  = _make_ridge(fresh_pre())
    if config.RUN_RF:      registry["Random Forest"]     = _make_rf(fresh_pre())
    if config.RUN_XGBOOST: registry["XGBoost"]           = _make_xgb(fresh_pre())

    tscv = TimeSeriesSplit(n_splits=config.CV_FOLDS)
    pipelines: dict    = {}
    val_results: dict  = {}
    test_results: dict = {}
    test_preds: dict   = {}
    cv_results: dict   = {}

    for name, pipe in registry.items():
        print(f"\n  ▸ {name}")

        if config.RUN_OPTUNA and name in ("XGBoost", "Random Forest"):
            print(f"    Optuna tuning ({config.OPTUNA_N_TRIALS} trials) …")
            if name == "XGBoost":
                pipe = _optuna_tune_xgb(X_train, y_train, feature_cols)
            else:
                pipe = _optuna_tune_rf(X_train, y_train, feature_cols)
        elif config.RUN_HYPERPARAMETER_SEARCH:
            param_grid = (config.XGB_PARAM_GRID if name == "XGBoost"
                          else config.RF_PARAM_GRID if name == "Random Forest"
                          else None)
            if param_grid:
                print("    GridSearchCV running …")
                gs = GridSearchCV(pipe, param_grid, cv=tscv,
                                  scoring="neg_mean_absolute_percentage_error",
                                  n_jobs=-1, verbose=0)
                gs.fit(X_train, y_train)
                pipe = gs.best_estimator_
                print(f"    Best params: {gs.best_params_}")
            else:
                pipe.fit(X_train, y_train)
        else:
            pipe.fit(X_train, y_train)

        cv = _cv_mape(pipe, X_train, y_train, tscv)
        cv_results[name] = cv
        print(f"    CV MAPE ({config.CV_FOLDS}-fold): {cv.mean():.2f}% ± {cv.std():.2f}%")

        yv: np.ndarray = np.asarray(pipe.predict(X_val),  dtype=np.float64)
        rv = evaluate_predictions(y_val, yv, label=name,
                                  min_actual_mu=config.MIN_GENERATION_MU_FOR_MAPE)
        val_results[name] = rv
        excl_v = rv["MAPE Rows Excl."]
        print(f"    Val   → MAPE {rv['MAPE (%)']:.2f}%  "
              f"RMSE {rv['RMSE (MU)']:.2f}  R² {rv['R²']:.4f}"
              + (f"  [{excl_v} micro-rows excl. from MAPE]" if excl_v > 0 else ""))

        yt: np.ndarray = np.asarray(pipe.predict(X_test), dtype=np.float64)
        rt = evaluate_predictions(y_test, yt, label=name,
                                  min_actual_mu=config.MIN_GENERATION_MU_FOR_MAPE)
        test_results[name] = rt
        test_preds[name]   = yt
        excl_t = rt["MAPE Rows Excl."]
        print(f"    Test  → MAPE {rt['MAPE (%)']:.2f}%  "
              f"RMSE {rt['RMSE (MU)']:.2f}  R² {rt['R²']:.4f}"
              + (f"  [{excl_t} micro-rows excl. from MAPE]" if excl_t > 0 else ""))

        pipelines[name] = pipe

    return pipelines, val_results, test_results, test_preds, cv_results


# ── SHAP analysis ─────────────────────────────────────────────────────────────

def run_shap_analysis(pipeline: Pipeline,
                      X_test: pd.DataFrame,
                      feature_cols: list,
                      model_name: str,
                      output_dir: str) -> pd.DataFrame:
    try:
        import shap  # type: ignore[import-untyped]
    except ImportError:
        print("[SHAP] Install with:  pip install shap")
        return pd.DataFrame()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"\n[SHAP] Computing SHAP values for {model_name} …")
    pre   = pipeline.named_steps["pre"]
    model = pipeline.named_steps["model"]

    cat_cols  = [c for c in feature_cols if c in ("region", "state")]
    num_cols  = [c for c in feature_cols if c not in cat_cols]
    cat_names = list(pre.named_transformers_["cat"]
                     .named_steps["encoder"]
                     .get_feature_names_out(cat_cols))
    all_names = num_cols + cat_names

    X_t = pre.transform(X_test)
    n   = min(config.SHAP_SAMPLE_SIZE, len(X_t))
    idx = np.random.choice(len(X_t), n, replace=False)
    X_s = X_t[idx]

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_s)

    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df   = (
        pd.DataFrame({"Feature": all_names, "Mean |SHAP|": mean_shap})
        .sort_values("Mean |SHAP|", ascending=False)
        .reset_index(drop=True)
    )

    fig, _ = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_s, feature_names=all_names,
                      max_display=20, show=False)
    plt.title(f"SHAP Summary — {model_name}", fontweight="bold")
    plt.tight_layout()
    safe = model_name.replace(" ", "_").lower()
    plt.savefig(f"{output_dir}/shap_beeswarm_{safe}.png", dpi=120, bbox_inches="tight")
    plt.close()

    top = shap_df.head(15)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["Feature"][::-1], top["Mean |SHAP|"][::-1],
            color="#e67e22", edgecolor="white")
    ax.set_xlabel("Mean |SHAP| (impact on prediction)")
    ax.set_title(f"Top 15 Features by SHAP — {model_name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{output_dir}/shap_bar_{safe}.png", dpi=120, bbox_inches="tight")
    plt.close()

    print(f"  Top 10:\n{shap_df.head(10).to_string(index=False)}")
    return shap_df


# ── LSTM forecaster ───────────────────────────────────────────────────────────

class LSTMForecaster:
    """Sequence-to-one LSTM trained per entity, scaled with MinMaxScaler."""

    def _build_model(self, n_features: int):
        from tensorflow.keras.models import Sequential  # type: ignore[import-untyped]
        from tensorflow.keras.layers import (LSTM, Dense, Dropout,  # type: ignore[import-untyped]
                                             BatchNormalization)
        m = Sequential([
            LSTM(config.LSTM_UNITS,
                 input_shape=(config.LSTM_LOOKBACK, n_features),
                 return_sequences=True),
            BatchNormalization(), Dropout(0.2),
            LSTM(config.LSTM_UNITS // 2),
            BatchNormalization(), Dropout(0.2),
            Dense(32, activation="relu"),
            Dense(1),
        ])
        m.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return m

    def _make_sequences(self, X: np.ndarray, y: np.ndarray):
        Xs, ys = [], []
        lb = config.LSTM_LOOKBACK
        for i in range(lb, len(X)):
            Xs.append(X[i - lb: i])
            ys.append(y[i])
        return np.array(Xs, dtype="float32"), np.array(ys, dtype="float32")

    def fit_predict(self, df: pd.DataFrame,
                    group_col: str,
                    num_feat_cols: list,
                    target_col: str,
                    train_end_date: str,
                    val_end_date: str) -> pd.DataFrame:
        from sklearn.preprocessing import MinMaxScaler
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau  # type: ignore[import-untyped]

        all_preds = []

        for entity, grp in df.groupby(group_col, observed=True):
            grp   = grp.sort_values("date").reset_index(drop=True)
            X_raw = grp[num_feat_cols].fillna(0).to_numpy(dtype=np.float32)
            y_raw = np.asarray(grp[target_col], dtype=np.float32).reshape(-1, 1)

            tr_mask = grp["date"] <= pd.Timestamp(train_end_date)
            va_mask = (grp["date"] > pd.Timestamp(train_end_date)) & \
                      (grp["date"] <= pd.Timestamp(val_end_date))
            te_mask = grp["date"] > pd.Timestamp(val_end_date)

            sx, sy = MinMaxScaler(), MinMaxScaler()
            sx.fit(X_raw[tr_mask]); sy.fit(y_raw[tr_mask])
            X_sc = sx.transform(X_raw)
            y_sc = sy.transform(y_raw).flatten()

            Xs_all, ys_all = self._make_sequences(X_sc, y_sc)
            lb   = config.LSTM_LOOKBACK
            n_tr = int(tr_mask.sum())
            n_va = int(va_mask.sum())

            Xs_tr = Xs_all[:n_tr - lb];          ys_tr = ys_all[:n_tr - lb]
            Xs_va = Xs_all[n_tr-lb: n_tr+n_va-lb]; ys_va = ys_all[n_tr-lb: n_tr+n_va-lb]
            Xs_te = Xs_all[n_tr+n_va-lb:];       ys_te = ys_all[n_tr+n_va-lb:]

            if len(Xs_tr) < 10 or len(Xs_te) == 0:
                continue

            model = self._build_model(X_sc.shape[1])
            callbacks = [
                EarlyStopping(patience=8, restore_best_weights=True),
                ReduceLROnPlateau(factor=0.5, patience=4),
            ]
            val_data = (Xs_va, ys_va) if len(Xs_va) > 0 else None
            model.fit(Xs_tr, ys_tr, validation_data=val_data,
                      epochs=config.LSTM_EPOCHS, batch_size=config.LSTM_BATCH,
                      callbacks=callbacks, verbose=0)

            preds  = sy.inverse_transform(
                model.predict(Xs_te, verbose=0).reshape(-1, 1)
            ).flatten()
            actual = sy.inverse_transform(ys_te.reshape(-1, 1)).flatten()
            dates  = grp.loc[te_mask, "date"].values[:len(preds)]

            all_preds.append(pd.DataFrame({
                group_col        : entity,
                "date"           : dates,
                target_col       : actual[:len(preds)],
                "lstm_predicted" : preds,
            }))

        if not all_preds:
            return pd.DataFrame()

        result = pd.concat(all_preds, ignore_index=True)
        result["lstm_error_pct"] = (
            (result[target_col] - result["lstm_predicted"]).abs() /
            result[target_col].replace(0, np.nan) * 100
        )
        return result


# ── Diebold-Mariano test ──────────────────────────────────────────────────────

def diebold_mariano_test(y_true: np.ndarray,
                          pred_benchmark: np.ndarray,
                          pred_challenger: np.ndarray,
                          h: int = 1) -> dict:
    """
    Diebold-Mariano (1995) test of equal predictive accuracy.

    H0: Both models have equal forecast accuracy (E[d_t] = 0)
    H1: Challenger is more accurate (E[d_t] < 0, one-sided)

    d_t = |e_benchmark_t|^2 - |e_challenger_t|^2

    Parameters
    ----------
    y_true          : actual values
    pred_benchmark  : predictions from the weaker model
    pred_challenger : predictions from the model being validated
    h               : forecast horizon (1 for one-step-ahead)

    Returns dict with DM statistic, p-value, and interpretation.
    """
    from scipy import stats

    e_b = y_true - pred_benchmark
    e_c = y_true - pred_challenger
    d   = e_b ** 2 - e_c ** 2          # loss differential

    n      = len(d)
    d_bar  = np.mean(d)

    # Newey-West variance (accounts for autocorrelation up to lag h-1)
    gamma0 = np.var(d, ddof=1)
    nw_var = gamma0
    for lag in range(1, h):
        gamma_l = np.cov(d[lag:], d[:-lag])[0, 1]
        nw_var += 2 * (1 - lag / h) * gamma_l
    nw_var = max(nw_var, 1e-12)        # prevent division by zero

    dm_stat = d_bar / np.sqrt(nw_var / n)
    p_value = float(stats.norm.cdf(dm_stat))   # one-sided: H1 = challenger better

    return {
        "DM Statistic" : round(float(dm_stat), 4),
        "p-value"      : round(p_value, 4),
        "Significant"  : p_value < 0.05,
        "Conclusion"   : (
            "Challenger is significantly more accurate (p < 0.05)"
            if p_value < 0.05
            else "No significant difference in accuracy (p ≥ 0.05)"
        ),
    }