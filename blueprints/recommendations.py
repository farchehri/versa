# blueprints/recommendations.py
from flask import Blueprint, jsonify
from common.data_util import load_data
from common.recommendation import compute_cluster_levers

recommendations_bp = Blueprint("recommendations", __name__, url_prefix="/api")

@recommendations_bp.route("/recommendations", methods=["GET"])
def recommendations():
    try:
        df = load_data()
        clusters = compute_cluster_levers(df)
        return jsonify({"clusters": clusters})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
