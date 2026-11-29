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
    RandomForestRegressor,
)
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.neural_network import MLPClassifier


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
}


def build_classifier(name, args=None):
    if name not in CLASSIFIERS:
        raise ValueError(
            f"Unknown classifier '{name}'. "
            f"Available classifiers: {list(CLASSIFIERS)}"
        )

    classifier_class = CLASSIFIERS[name]
    return classifier_class(**(args or {}))
