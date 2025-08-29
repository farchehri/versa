# blueprints/insights.py
from flask import Blueprint, jsonify
from common.data_util import load_model, load_data, FEATURE_COLUMNS, N_CLUSTERS
import numpy as np

insights_bp = Blueprint("insights", __name__, url_prefix="/api")

@insights_bp.route("/insights", methods=["GET"])
def cluster_strengths():
    try:
        kmeans = load_model()
        df = load_data()
        X = df[FEATURE_COLUMNS]
        labels = kmeans.predict(X)
        df["cluster"] = labels

        # cluster centroids
        centroids = kmeans.cluster_centers_

        # normalize across clusters for comparison
        centroids_norm = (centroids - centroids.min(axis=0)) / (
            centroids.max(axis=0) - centroids.min(axis=0) + 1e-9
        )

        clusters = []
        for cid in range(N_CLUSTERS):
            centroid = centroids[cid].tolist()
            centroid_norm = centroids_norm[cid].tolist()

            strengths = []
            weaknesses = []
            for i, fname in enumerate(FEATURE_COLUMNS):
                if centroid_norm[i] > 0.75:
                    strengths.append(fname)
                elif centroid_norm[i] < 0.25:
                    weaknesses.append(fname)

            clusters.append({
                "id": cid,
                "label": f"Cluster {cid}",
                "centroid": centroid,
                "strengths": strengths,
                "weaknesses": weaknesses,
            })

        return jsonify({
            "k": N_CLUSTERS,
            "feature_names": FEATURE_COLUMNS,
            "clusters": clusters,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500
