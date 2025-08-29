# common/predictive.py
import os
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Tuple
from sklearn.ensemble import RandomForestRegressor

import config
from .data_util import load_data

TARGET_COLUMN = getattr(config, "TARGET_COLUMN", "index100")
FEATURE_COLUMNS = config.FEATURE_COLUMNS
REG_MODEL_PATH = getattr(config, "REGRESSION_MODEL_FILENAME", "data/refah-welfare-regressor.joblib")


def ensure_regression_model() -> str:
    """Train and persist a simple regressor if it doesn't exist."""
    if not os.path.exists(REG_MODEL_PATH):
        df = load_data()
        missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for regression: {missing}")
        X = df[FEATURE_COLUMNS].values
        y = df[TARGET_COLUMN].values
        # Simple, robust baseline model
        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            max_depth=None,
        )
        model.fit(X, y)
        joblib.dump(model, REG_MODEL_PATH)
    return REG_MODEL_PATH


def load_regression_model():
    ensure_regression_model()
    return joblib.load(REG_MODEL_PATH)


def apply_changes(df: pd.DataFrame, changes: Dict[str, float]) -> pd.DataFrame:
    """Apply percentage changes to selected normalized features (in-place copy). Clips to [0,1].
    changes: {feature_name: pct_change} where +10 means +10%.
    """
    if not changes:
        return df.copy()
    df2 = df.copy()
    for feat, pct in changes.items():
        if feat not in df2.columns:
            raise KeyError(f"Unknown feature: {feat}")
        # percentage change
        df2[feat] = df2[feat] * (1.0 + float(pct) / 100.0)
        # clip conservative: these are *_norm, keep within [0, 1]
        df2[feat] = df2[feat].clip(lower=0.0, upper=1.0)
    return df2


def predict_welfare(df: pd.DataFrame) -> np.ndarray:
    model = load_regression_model()
    X = df[FEATURE_COLUMNS].values
    return model.predict(X)


def feature_importances() -> Dict[str, float]:
    model = load_regression_model()
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_.tolist()
        return {f: float(v) for f, v in zip(FEATURE_COLUMNS, imps)}
    return {f: 0.0 for f in FEATURE_COLUMNS}


def residuals_df() -> pd.DataFrame:
    """Return DF with actual, predicted, residual and z-score for residuals."""
    df = load_data()
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"TARGET_COLUMN '{TARGET_COLUMN}' not in data")
    y_pred = predict_welfare(df)
    resid = df[TARGET_COLUMN].values - y_pred
    mu, sigma = float(np.mean(resid)), float(np.std(resid) + 1e-9)
    z = (resid - mu) / sigma
    out = df.copy()
    out["predicted"] = y_pred
    out["residual"] = resid
    out["residual_z"] = z
    return out
