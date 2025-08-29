# blueprints/anomalies.py
from flask import Blueprint, jsonify, request
import numpy as np
from common.predictive import residuals_df

anomalies_bp = Blueprint("anomalies", __name__, url_prefix="/api")

@anomalies_bp.route("/anomalies", methods=["GET"])
def anomalies():
    try:
        z_thresh = float(request.args.get("z", 2.5))
        df = residuals_df()
        out = df[df["residual_z"].abs() >= z_thresh].copy()
        # keep light payload
        cols = [c for c in ["city", "province"] if c in out.columns]
        cols += ["predicted", "residual", "residual_z"]
        out = out[cols]
        # limit
        out = out.sort_values("residual_z", key=lambda s: s.abs(), ascending=False).head(100)
        return jsonify({
            "threshold_z": z_thresh,
            "count": int(len(out)),
            "anomalies": out.to_dict(orient="records")
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
