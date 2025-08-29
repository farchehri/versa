# blueprints/simulation.py
from flask import Blueprint, request, jsonify
from common.data_util import load_model, load_data, assign_cluster_labels, FEATURE_COLUMNS, N_CLUSTERS

simulation_bp = Blueprint("simulation", __name__, url_prefix="/api")

@simulation_bp.route("/simulate", methods=["POST"])
def simulate():
    try:
        data = request.json
        field_n = data.get("field")
        pct = float(data.get("percentage", 0))

        kmeans = load_model()
        df = load_data()
        df_features = df[FEATURE_COLUMNS].copy()

        # baseline clusters
        df["before_cluster"] = kmeans.predict(df_features)

        if field_n not in df_features.columns:
            return jsonify({"error": f"Unknown feature: {field_n}"}), 400

        # apply policy change
        df_features[field_n] = df_features[field_n] * (1 + pct / 100)
        df["after_cluster"] = kmeans.predict(df_features)

        clusters_before = df["before_cluster"].value_counts().sort_index().to_dict()
        clusters_after = df["after_cluster"].value_counts().sort_index().to_dict()

        label_map = assign_cluster_labels(df, cluster_col="after_cluster", score_col="index100")




        # build updated clusters (like /summary but after sim)
        clusters_summary_new = []
        for cid in range(N_CLUSTERS):
            members = df[df["after_cluster"] == cid]
            size = len(members)
            if size > 0:
                centroid = members[FEATURE_COLUMNS].mean().tolist()
            else:
                centroid = [0] * len(FEATURE_COLUMNS)
            clusters_summary_new.append({
                "id": cid,
                "label": label_map.get(cid, f"Cluster {cid}"),
                "size": size,
                "centroid": centroid
            })


        return jsonify({
            "k": N_CLUSTERS,
            "feature_names": FEATURE_COLUMNS,
            "clusters": clusters_summary_new,
            "field": field_n,
            "percentage": pct,
            "clusters_before": clusters_before,
            "clusters_after": clusters_after
        })


    except Exception as e:
        return jsonify({"error": str(e)}), 500
