"""Group week-4 enrolments by their recorded VLE engagement with K-means.

The input table comes from classification.features.build_feature_table(), so
Clustering uses exactly the same enrolments (still registered on day 27) and
the same activity window (VLE clicks dated on or before day 27).

Steps:
  1. pick the clustering features          -> usable_inputs()
  2. scale them so they are comparable     -> scale_features()
  3. try several cluster counts            -> compare_cluster_counts()
  4. fit the chosen number of clusters     -> fit_clusters()
  5. describe each cluster in plain units  -> cluster_profiles()
  6. compare later outcomes (description)  -> outcomes_by_cluster()
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# ---------------------------------------------------------------------------
# Clustering inputs
# ---------------------------------------------------------------------------
# Six features that are easy to explain to a tutor: how many days the student
# was active, how many different resources they opened, and how many clicks
# they made in each of weeks 1-4.
#
# active_days and distinct_resources are the shared Classification features.
# They count all recorded activity up to day 27, including any days before
# the module started (day 0). The weekly click columns cover days 0-27 only.
#
# Left out on purpose:
#   * total_clicks      - it is the sum of the weekly clicks plus pre-start
#                         clicks, so including it would count click volume
#                         twice and give it extra weight.
#   * pre_start_clicks  - it would add a fifth click-volume column, and the
#                         time available before day 0 differs between
#                         students who registered early and late.
#   * id_student, code_module, code_presentation, final_result, is_fail -
#                         identifiers and outcomes are never clustering inputs.
CLUSTER_FEATURES = [
    "active_days",
    "distinct_resources",
    "clicks_week_1",
    "clicks_week_2",
    "clicks_week_3",
    "clicks_week_4",
]

RANDOM_SEED = 42
CLUSTER_COUNTS_TO_COMPARE = [2, 3, 4, 5, 6]

# Chosen after comparing silhouette, cluster sizes and how easy the profiles
# are to interpret on the real data (see clustering/README.md).
# It can be changed from the terminal with --clusters.
CHOSEN_CLUSTER_COUNT = 3

MIN_ENROLMENTS_PER_CLUSTER = 20   # fewer than this per cluster is too little to describe
SILHOUETTE_SAMPLE_SIZE = 10000    # scoring all 27,000 rows is slow; a fixed sample is enough

# Neutral, relative names. Cluster 1 always has the least recorded activity.
RANK_WORDS = {
    2: ["Lower", "Higher"],
    3: ["Lowest", "Middle", "Highest"],
    4: ["Lowest", "Lower-middle", "Upper-middle", "Highest"],
    5: ["Lowest", "Low", "Middle", "High", "Highest"],
    6: ["Lowest", "Low", "Lower-middle", "Upper-middle", "High", "Highest"],
}


class ClusteringError(Exception):
    """Raised with a clear message when clustering cannot run."""


def usable_inputs(table):
    """The clustering inputs: one row per enrolment, only CLUSTER_FEATURES."""
    return table[CLUSTER_FEATURES].dropna()


def scale_features(inputs):
    """Make the six features comparable before measuring distances.

    1. log(1 + x): click counts are very skewed (a few enrolments have
       thousands of clicks). The log stops those few from dominating.
    2. Standard scaling: each feature gets mean 0 and standard deviation 1,
       so days, resources and clicks count equally. K-means uses plain
       distances, so without this the feature with the biggest numbers
       (clicks) would decide the clusters on its own.

    inputs is the feature matrix: one row per module enrolment and one column
    per feature, in CLUSTER_FEATURES order. The result is a NumPy array with
    the same shape, e.g. (27528, 6) on the full data.

    Returns the fitted scaler (to reuse later) and the scaled values.
    """
    scaler = Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("standardise", StandardScaler()),
    ])
    scaled_values = scaler.fit_transform(inputs)
    return scaler, scaled_values


def too_few_records_reason(inputs, n_clusters):
    """Return why n_clusters cannot be fitted, or None if it is fine."""
    needed = MIN_ENROLMENTS_PER_CLUSTER * n_clusters
    if len(inputs) < needed:
        return (f"only {len(inputs)} usable enrolments; at least {needed} are needed "
                f"for {n_clusters} clusters ({MIN_ENROLMENTS_PER_CLUSTER} per cluster)")

    different_patterns = len(inputs.drop_duplicates())
    if different_patterns < n_clusters:
        return (f"only {different_patterns} different engagement patterns; "
                f"cannot form {n_clusters} clusters")
    return None


def run_kmeans(scaled_values, n_clusters, seed=RANDOM_SEED):
    """Fit K-means. n_init=10 tries 10 starting points and keeps the best;
    random_state makes the result the same on every run."""
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    labels = kmeans.fit_predict(scaled_values)
    return kmeans, labels


def silhouette(scaled_values, labels, seed=RANDOM_SEED):
    """Silhouette score from -1 to 1. Higher means the clusters are better
    separated from each other. A fixed random sample keeps it fast."""
    if len(scaled_values) > SILHOUETTE_SAMPLE_SIZE:
        sample_size = SILHOUETTE_SAMPLE_SIZE
    else:
        sample_size = None  # small data: use every row
    score = silhouette_score(scaled_values, labels, sample_size=sample_size, random_state=seed)
    return float(score)


def compare_cluster_counts(inputs, scaled_values, counts=CLUSTER_COUNTS_TO_COMPARE,
                           seed=RANDOM_SEED):
    """Fit K-means for each cluster count and record silhouette and sizes.

    A count that cannot be fitted stays in the list with the reason, so the
    report shows it was skipped instead of silently leaving it out.
    """
    comparison = []
    for n_clusters in counts:
        reason = too_few_records_reason(inputs, n_clusters)
        if reason:
            comparison.append({"k": n_clusters, "skipped": reason})
            continue

        kmeans, labels = run_kmeans(scaled_values, n_clusters, seed)
        sizes = np.bincount(labels, minlength=n_clusters)
        comparison.append({
            "k": n_clusters,
            "silhouette": round(silhouette(scaled_values, labels, seed), 4),
            "smallest_share": round(float(sizes.min() / len(inputs)), 4),
            "largest_share": round(float(sizes.max() / len(inputs)), 4),
        })
    return comparison


def fit_clusters(inputs, scaled_values, n_clusters, seed=RANDOM_SEED):
    """Fit the final K-means and number the clusters 1..k by activity.

    K-means numbers its clusters in no particular order, so we renumber them:
    each cluster centre's average scaled value measures its overall activity,
    and cluster 1 is the centre with the lowest average.

    Returns the fitted K-means, the cluster number for every row, and a
    dictionary from the K-means label to our cluster number.
    """
    reason = too_few_records_reason(inputs, n_clusters)
    if reason:
        raise ClusteringError(f"Cannot fit {n_clusters} clusters: {reason}.")

    kmeans, labels = run_kmeans(scaled_values, n_clusters, seed)

    centre_activity = kmeans.cluster_centers_.mean(axis=1)
    least_to_most_active = np.argsort(centre_activity)
    label_to_cluster = {}
    for position, kmeans_label in enumerate(least_to_most_active):
        label_to_cluster[int(kmeans_label)] = position + 1

    cluster_numbers = np.array([label_to_cluster[label] for label in labels])
    return kmeans, cluster_numbers, label_to_cluster


def cluster_label(cluster_number, n_clusters):
    """Neutral, relative label such as 'Lowest recorded VLE activity'."""
    words = RANK_WORDS.get(n_clusters)
    if words is None:
        return f"Activity level {cluster_number} of {n_clusters}"
    return f"{words[cluster_number - 1]} recorded VLE activity"


def cluster_profiles(inputs, cluster_numbers, n_clusters):
    """Size and median feature values (original units) for each cluster.

    Medians are used rather than means because a few very active enrolments
    would pull a mean far above what a typical member of the cluster did.
    """
    profiles = []
    for number in range(1, n_clusters + 1):
        # cluster_numbers == number is a True/False value for every row;
        # using it inside [ ] keeps only the enrolments in this cluster.
        members = inputs[cluster_numbers == number]
        medians = members.median()  # one median per feature column, in original units
        profiles.append({
            "cluster": number,
            "label": cluster_label(number, n_clusters),
            "enrolments": int(len(members)),
            "share": round(len(members) / len(inputs), 4),
            "median": {feature: float(medians[feature]) for feature in CLUSTER_FEATURES},
        })
    return profiles


def outcomes_by_cluster(final_results, cluster_numbers, n_clusters):
    """Share of each final result per cluster - a separate description only.

    final_result is NOT a clustering input. It is looked up only after the
    clusters are fixed, to describe how the groups' later outcomes differed.

    Denominator: every share is out of ALL enrolments in that cluster,
    including those that later withdrew, so the three shares add up to 1.
    (results == "Fail").mean() is the number of True values divided by the
    number of rows in the cluster.
    """
    rows = []
    for number in range(1, n_clusters + 1):
        results = final_results[cluster_numbers == number]  # this cluster's rows only
        rows.append({
            "cluster": number,
            "enrolments": int(len(results)),
            "pass_or_distinction": round(float(results.isin(["Pass", "Distinction"]).mean()), 4),
            "fail": round(float((results == "Fail").mean()), 4),
            "withdrawn": round(float((results == "Withdrawn").mean()), 4),
        })
    return rows
