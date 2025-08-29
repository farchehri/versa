# blueprints/forecast.py
from flask import Blueprint, request, jsonify
import numpy as np
from common.data_util import load_data, FEATURE_COLUMNS
from common.predictive import apply_changes, predict_welfare, feature_importances

forecast_bp = Blueprint("forecast", __name__, url_prefix="/api")

@forecast_bp.route("/forecast", methods=["POST"])
def forecast():
    try:
        body = request.get_json(force=True) or {}
        changes = body.get("changes", {})  # { feature: pct_change }

        df = load_data()
        # baseline prediction (model-based)
        y0 = predict_welfare(df)

        # apply changes and predict again
        df_after = apply_changes(df, changes)
        y1 = predict_welfare(df_after)

        delta = float(np.mean(y1) - np.mean(y0))
        resp = {
            "features": FEATURE_COLUMNS,
            "changes": changes,
            "mean_welfare_before": float(np.mean(y0)),
            "mean_welfare_after": float(np.mean(y1)),
            "delta": delta,
            "feature_importances": feature_importances(),
        }
        return jsonify(resp)
    except KeyError as ke:
        return jsonify({"error": str(ke)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500
