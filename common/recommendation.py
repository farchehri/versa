# common/recommendation.py
from typing import Dict, List
import pandas as pd
import numpy as np

import config
from .data_util import load_data, load_model, assign_cluster_labels, FEATURE_COLUMNS, N_CLUSTERS
from .predictive import feature_importances

# A simple, transparent scoring: leverage = importance * headroom
# headroom for normalized features is (1 - mean_value) assuming higher is better.


def compute_cluster_levers(df: pd.DataFrame) -> List[Dict]:
    kmeans = load_model()
    labels = kmeans.predict(df[FEATURE_COLUMNS])
    df = df.copy()
    df["cluster"] = labels

    # human-readable labels by welfare score
    label_map = assign_cluster_labels(df, cluster_col="cluster", score_col=getattr(config, "TARGET_COLUMN", "index100"))

    # global importances from the regressor
    imps_map = feature_importances()

    clusters_out = []
    for cid in range(N_CLUSTERS):
        members = df[df["cluster"] == cid]
        if members.empty:
            clusters_out.append({"id": cid, "label": label_map.get(cid, f"Cluster {cid}"), "levers": []})
            continue
        means = members[FEATURE_COLUMNS].mean().to_dict()
        levers = []
        for f in FEATURE_COLUMNS:
            imp = imps_map.get(f, 0.0)
            headroom = max(0.0, 1.0 - float(means[f]))  # features are *_norm
            score = imp * headroom
            levers.append({"feature": f, "importance": float(imp), "headroom": float(headroom), "score": float(score)})
        levers = sorted(levers, key=lambda x: x["score"], reverse=True)[:5]
        clusters_out.append({
            "id": cid,
            "label": label_map.get(cid, f"Cluster {cid}"),
            "levers": levers
        })
    return clusters_out
