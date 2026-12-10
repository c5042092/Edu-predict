"""Explain the engagement clusters: what defines each one, and why a student is in it.

K-means puts a student in the cluster with the nearest centre. The squared distance to a
centre is a sum over the features, so it can be split exactly into one part per feature.
This explains the clustering itself, with no approximation.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.xai.explain import FEATURES_FILE, FRIENDLY_NAMES, RANDOM_STATE, describe_value

CLUSTERS_FILE = FEATURES_FILE.parent / "clusters.csv"
KEY = ["id_student", "code_module", "code_presentation"]

# Same features and number of clusters as 02-clustering.ipynb.
CLUSTER_FEATURES = [
    "vle_active_days",
    "vle_clicks_week1",
    "vle_clicks_week2",
    "vle_clicks_week3",
    "vle_clicks_week4",
]
CLUSTER_NAMES = {1: "almost no activity", 2: "moderate activity", 3: "high activity"}

# Above this ratio (distance to own centre / distance to next centre) a student is borderline.
BORDERLINE_RATIO = 0.9


class ClusterModel:
    """The team's K-means clustering, with clusters numbered 1 (least) to 3 (most active)."""

    def __init__(self, features):
        self.scaler = make_pipeline(FunctionTransformer(np.log1p), StandardScaler())
        scaled = self.scaler.fit_transform(features[CLUSTER_FEATURES])
        kmeans = KMeans(n_clusters=len(CLUSTER_NAMES), n_init=10, random_state=RANDOM_STATE)
        centres = kmeans.fit(scaled).cluster_centers_
        # K-means numbers clusters arbitrarily, so sort them from least to most active.
        self.centres = centres[np.argsort(centres.mean(axis=1))]

    def squared_gaps(self, features):
        """Squared gap to every centre, per feature. Shape: students x clusters x features."""
        scaled = self.scaler.transform(features[CLUSTER_FEATURES])
        return (scaled[:, None, :] - self.centres[None, :, :]) ** 2

    def predict(self, features):
        """Number of the nearest cluster for each student."""
        return self.squared_gaps(features).sum(axis=2).argmin(axis=1) + 1


@lru_cache(maxsize=1)
def load_clusters():
    """Load the feature table with the saved cluster labels, and recreate the model behind them.

    The clustering notebook saves only the labels, so K-means is fitted again with the same
    settings. If it does not give the saved labels, we stop: we would be explaining
    different clusters.
    Returns model, table (the features plus a "cluster" column).
    """
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(f"{FEATURES_FILE} not found. Run src/features/build_features.py first.")
    if not CLUSTERS_FILE.exists():
        raise FileNotFoundError(f"{CLUSTERS_FILE} not found. Run notebooks/02-clustering.ipynb first.")
    table = pd.read_csv(FEATURES_FILE).merge(
        pd.read_csv(CLUSTERS_FILE), on=KEY, how="left", validate="one_to_one"
    )
    model = ClusterModel(table)
    if not (model.predict(table) == table["cluster"]).all():
        raise ValueError("clusters.csv does not match the features. Run 02-clustering.ipynb again.")
    return model, table


def switch_importance(model, features, n_repeats=10):
    """Share of students who change cluster when one feature is shuffled, largest first.

    The same idea as permutation importance. There is no right answer to score against in
    clustering, so we count how many assignments change instead.
    """
    original = model.predict(features)
    rng = np.random.RandomState(RANDOM_STATE)
    switched = {}
    for feature in CLUSTER_FEATURES:
        shuffled = features[CLUSTER_FEATURES].copy()
        shares = []
        for _ in range(n_repeats):
            shuffled[feature] = rng.permutation(features[feature].to_numpy())
            shares.append((model.predict(shuffled) != original).mean())
        switched[feature] = np.mean(shares)
    return pd.Series(switched, name="share_switched").sort_values(ascending=False)


def fit_rules(table, train_index, test_index, max_depth=2):
    """Small decision tree that describes the clusters as simple rules.

    It imitates K-means, so it also returns its fidelity: the share of unseen students it
    puts in the same cluster as K-means. Low fidelity would make the rules misleading.
    """
    tree = DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_STATE)
    tree.fit(table.loc[train_index, CLUSTER_FEATURES], table.loc[train_index, "cluster"])
    fidelity = tree.score(table.loc[test_index, CLUSTER_FEATURES], table.loc[test_index, "cluster"])
    return tree, fidelity


def cluster_contributions(model, student_row):
    """Why one student is in their cluster and not in the next nearest one.

    Returns cluster, next_cluster, and one number per feature: how much closer the student is
    to their own centre than to the next one. Positive supports the cluster, negative speaks
    against it. The numbers add up to the difference in squared distance.
    """
    row = pd.DataFrame([student_row[CLUSTER_FEATURES].astype(float)])
    gaps = model.squared_gaps(row)[0]
    own, following = np.argsort(gaps.sum(axis=1))[:2]
    return own + 1, following + 1, pd.Series(gaps[following] - gaps[own], index=CLUSTER_FEATURES)


def cluster_card(model, student_row):
    """Plain-English explanation of one student's cluster.

    Returns a dict with cluster, cluster_name, next_cluster, borderline, reasons_for (up to
    3 sentences) and reasons_against (up to 2).
    """
    cluster, next_cluster, contributions = cluster_contributions(model, student_row)
    row = pd.DataFrame([student_row[CLUSTER_FEATURES].astype(float)])
    distances = np.sqrt(model.squared_gaps(row)[0].sum(axis=1))

    def sentence(feature, better, worse):
        value = describe_value(student_row[feature])
        return f"{FRIENDLY_NAMES[feature]}: {value}. This fits cluster {better} better than cluster {worse}."

    supports = contributions[contributions > 0].nlargest(3).index
    opposes = contributions[contributions < 0].nsmallest(2).index
    return {
        "cluster": int(cluster),
        "cluster_name": CLUSTER_NAMES[cluster],
        "next_cluster": int(next_cluster),
        "borderline": bool(distances[cluster - 1] / distances[next_cluster - 1] > BORDERLINE_RATIO),
        "reasons_for": [sentence(f, cluster, next_cluster) for f in supports],
        "reasons_against": [sentence(f, next_cluster, cluster) for f in opposes],
    }


def classifier_by_cluster(y_true, flagged, clusters):
    """How well the at-risk classifier works inside each cluster."""
    results = pd.DataFrame({"actual": y_true, "flagged": flagged, "cluster": clusters})
    rows = {
        cluster: {
            "students": len(group),
            "actual_rate": group["actual"].mean(),
            "flagged_rate": group["flagged"].mean(),
            "recall": recall_score(group["actual"], group["flagged"]),
            "precision": precision_score(group["actual"], group["flagged"]),
            "at_risk_missed": int(((group["actual"] == 1) & (group["flagged"] == 0)).sum()),
        }
        for cluster, group in results.groupby("cluster")
    }
    return pd.DataFrame(rows).T.rename_axis("cluster").astype({"students": int, "at_risk_missed": int})
