# common/data_util.py
import os
import pandas as pd
import joblib
from sklearn.cluster import KMeans
import config 

N_CLUSTERS = config.N_CLUSTERS
SRC_CSV = config.SRC_CSV
MODEL_FILENAME = config.MODEL_FILENAME

FEATURE_COLUMNS = config.FEATURE_COLUMNS

def ensure_model():
    """Make sure trained model exists."""
    if not os.path.exists(MODEL_FILENAME):
        df = pd.read_csv(SRC_CSV)
        X = df[FEATURE_COLUMNS]
        kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init='auto')
        kmeans.fit(X)
        joblib.dump(kmeans, MODEL_FILENAME)
    return MODEL_FILENAME

def load_model():
    #ensure_model()
    return joblib.load(MODEL_FILENAME)

def load_data():
    return pd.read_csv(SRC_CSV)


def assign_cluster_labels(df, cluster_col="cluster", score_col="index100"):
    """
    Assign socio-economic labels to clusters based on avg welfare score.
    """
    #labels_by_rank = ["Prosperous", "Stable", "Vulnerable", "Deprived"]
    labels_by_rank = ["mrfh", "mtvst", "zaif", "mhrom"]

    if score_col not in df.columns:
        return {cid: f"Cluster {cid}" for cid in df[cluster_col].unique()}

    avg_scores = df.groupby(cluster_col)[score_col].mean().to_dict()

    # Sort clusters by welfare (descending)
    sorted_clusters = sorted(avg_scores.items(), key=lambda x: x[1], reverse=True)

    cluster_labels = {}
    for rank, (cid, _) in enumerate(sorted_clusters):
        cluster_labels[cid] = labels_by_rank[rank]

    return cluster_labels