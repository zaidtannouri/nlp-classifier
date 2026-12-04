import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import (
    RidgeClassifier,
    LogisticRegression,
    SGDClassifier,
    Perceptron,
)
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.neighbors import (
    KNeighborsClassifier,
    RadiusNeighborsClassifier,
)
from sklearn.naive_bayes import (
    GaussianNB,
    MultinomialNB,
    ComplementNB,
    BernoulliNB,
)
from sklearn.tree import DecisionTreeClassifier, ExtraTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    BaggingClassifier,
    VotingClassifier,
    StackingClassifier,
)
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import normalize


# ============================================================
# Optional classifiers
# ============================================================

OPTIONAL_CLASSIFIERS = {}

try:
    from xgboost import XGBClassifier

    OPTIONAL_CLASSIFIERS["XGBClassifier"] = XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from catboost import CatBoostClassifier

    OPTIONAL_CLASSIFIERS["CatBoostClassifier"] = CatBoostClassifier
except ImportError:
    CatBoostClassifier = None


# ============================================================
# Anchor (class embedding) helpers
#
# These live here, not in the search script, so that fitted
# pipelines saved with joblib can be loaded from any script.
# ============================================================

ANCHOR_CLASSIFIER_NAME = "AnchorClassifier"


class AnchorFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Turns embeddings into features based on the class embeddings
    (the ArcFace class weight matrix, shape [num_classes, dim]).

    mode="similarity" -> cosine similarity to every class embedding
    mode="concat"     -> [embeddings, cosine similarity]
    """

    def __init__(self, anchors, mode="similarity"):
        self.anchors = anchors
        self.mode = mode

    def fit(self, X, y=None):
        if self.mode not in ("similarity", "concat"):
            raise ValueError(
                f"Unknown mode {self.mode!r}. "
                "Use 'similarity' or 'concat'."
            )

        anchors = np.asarray(self.anchors, dtype=np.float32)

        if anchors.ndim != 2:
            raise ValueError("Anchors must be 2-dimensional.")

        if anchors.shape[1] != X.shape[1]:
            raise ValueError(
                f"Anchor dimension ({anchors.shape[1]}) does not match "
                f"embedding dimension ({X.shape[1]})."
            )

        self.anchors_ = normalize(anchors, norm="l2")
        self.n_features_in_ = X.shape[1]

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)

        similarity = normalize(X, norm="l2") @ self.anchors_.T

        if self.mode == "similarity":
            return similarity

        return np.hstack([X, similarity])


class AnchorClassifier(ClassifierMixin, BaseEstimator):
    """
    Training-free baseline: predict the class whose class embedding
    has the highest cosine similarity to the sample.

    Requires labels to be integer indices matching the anchor rows.
    """

    def __init__(self, anchors):
        self.anchors = anchors

    def fit(self, X, y):
        anchors = np.asarray(self.anchors, dtype=np.float32)
        y = np.asarray(y)

        if anchors.ndim != 2 or anchors.shape[1] != X.shape[1]:
            raise ValueError(
                "Anchors must have shape [num_classes, embedding_dim]."
            )

        if y.min() < 0 or y.max() >= len(anchors):
            raise ValueError(
                "Labels must be integer indices of the class embeddings."
            )

        self.classes_ = np.unique(y)
        self.anchors_ = normalize(anchors, norm="l2")
        self.n_features_in_ = X.shape[1]

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float32)

        return normalize(X, norm="l2") @ self.anchors_.T

    def predict(self, X):
        return np.argmax(self.decision_function(X), axis=1)


# ============================================================
# Classifier registry
# ============================================================

CLASSIFIERS = {
    # Linear models
    "RidgeClassifier": RidgeClassifier,
    "LogisticRegression": LogisticRegression,
    "SGDClassifier": SGDClassifier,
    "Perceptron": Perceptron,

    # Support vector machines
    "SVC": SVC,
    "LinearSVC": LinearSVC,
    "NuSVC": NuSVC,

    # Nearest neighbors
    "KNeighborsClassifier": KNeighborsClassifier,
    "RadiusNeighborsClassifier": RadiusNeighborsClassifier,

    # Naive Bayes
    "GaussianNB": GaussianNB,
    "MultinomialNB": MultinomialNB,
    "ComplementNB": ComplementNB,
    "BernoulliNB": BernoulliNB,

    # Trees
    "DecisionTreeClassifier": DecisionTreeClassifier,
    "ExtraTreeClassifier": ExtraTreeClassifier,

    # Ensemble models
    "RandomForestClassifier": RandomForestClassifier,
    "ExtraTreesClassifier": ExtraTreesClassifier,
    "HistGradientBoostingClassifier": HistGradientBoostingClassifier,
    "AdaBoostClassifier": AdaBoostClassifier,
    "GradientBoostingClassifier": GradientBoostingClassifier,
    "BaggingClassifier": BaggingClassifier,
    "VotingClassifier": VotingClassifier,
    "StackingClassifier": StackingClassifier,

    # Discriminant analysis
    "LinearDiscriminantAnalysis": LinearDiscriminantAnalysis,
    "QuadraticDiscriminantAnalysis": QuadraticDiscriminantAnalysis,

    # Neural networks
    "MLPClassifier": MLPClassifier,

    # Optional classifiers
    **OPTIONAL_CLASSIFIERS,
}

# Not part of CLASSIFIERS on purpose: it needs anchors, so the search
# script runs it only in the "anchor_baseline" feature mode.
SPECIAL_CLASSIFIERS = {
    ANCHOR_CLASSIFIER_NAME: AnchorClassifier,
}


# ============================================================
# Ensemble defaults
# ============================================================

def _default_voting_estimators():
    """Base estimators for hard voting."""

    return [
        (
            "logistic",
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
            ),
        ),
        (
            "linear_svc",
            LinearSVC(
                random_state=42,
            ),
        ),
    ]


def _default_stacking_estimators():
    """Base estimators for stacking."""

    return [
        (
            "logistic",
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=150,
                random_state=42,
            ),
        ),
        (
            "linear_svc",
            LinearSVC(
                random_state=42,
            ),
        ),
    ]


# ============================================================
# Classifier construction
# ============================================================

def build_classifier(name, args=None):
    """
    Construct a classifier by its registered name.

    Custom arguments override the defaults.
    All classifiers run on CPU.
    """

    classifier_args = dict(args or {})

    if name in SPECIAL_CLASSIFIERS:
        return SPECIAL_CLASSIFIERS[name](**classifier_args)

    if name not in CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier {name!r}. "
            f"Available classifiers: {list(CLASSIFIERS)}"
        )

    if name == "VotingClassifier":
        classifier_args.setdefault(
            "estimators",
            _default_voting_estimators(),
        )
        classifier_args.setdefault("voting", "hard")

    elif name == "StackingClassifier":
        classifier_args.setdefault(
            "estimators",
            _default_stacking_estimators(),
        )
        classifier_args.setdefault(
            "final_estimator",
            LogisticRegression(
                max_iter=2000,
                random_state=42,
            ),
        )
        classifier_args.setdefault("cv", 5)

    elif name == "XGBClassifier":
        classifier_args.setdefault("n_estimators", 300)
        classifier_args.setdefault("max_depth", 6)
        classifier_args.setdefault("learning_rate", 0.05)
        classifier_args.setdefault("tree_method", "hist")
        classifier_args.setdefault("eval_metric", "mlogloss")
        classifier_args.setdefault("n_jobs", -1)

    elif name == "CatBoostClassifier":
        classifier_args.setdefault("iterations", 500)
        classifier_args.setdefault("depth", 6)
        classifier_args.setdefault("learning_rate", 0.05)
        classifier_args.setdefault("verbose", False)
        classifier_args.setdefault("allow_writing_files", False)

    return CLASSIFIERS[name](**classifier_args)


def get_available_classifiers():
    """Return all classifiers available in the current environment."""

    return list(CLASSIFIERS)