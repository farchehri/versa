# blueprints/segments.py
from flask import Blueprint, jsonify
from common.data_util import load_model, load_data, assign_cluster_labels, FEATURE_COLUMNS, N_CLUSTERS
import numpy as np

segments_bp = Blueprint("segments", __name__, url_prefix="/api")

@segments_bp.route("/summary", methods=["GET"])
def get_summary():
    try:
        kmeans = load_model()
        df = load_data()

        # predict clusters
        X = df[FEATURE_COLUMNS]
        labels = kmeans.predict(X)
        df["cluster"] = labels

        # human-readable labels
        label_map = assign_cluster_labels(df, cluster_col="cluster", score_col="index100")

        clusters = []
        for cid in range(N_CLUSTERS):
            members = df[df["cluster"] == cid]
            size = len(members)

            if size > 0:
                # align centroid values to FEATURE_COLUMNS order
                centroid = members[FEATURE_COLUMNS].mean().tolist()
            else:
                centroid = [0.0] * len(FEATURE_COLUMNS)

            clusters.append({
                "id": cid,
                "label": label_map.get(cid, f"Cluster {cid}"),
                "size": size,
                "centroid": centroid
            })

        return jsonify({
            "k": N_CLUSTERS,
            "feature_names": FEATURE_COLUMNS,
            "clusters": clusters
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
