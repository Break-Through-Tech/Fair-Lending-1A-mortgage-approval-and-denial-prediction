"""Training-only preprocessing and candidate model definitions."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier

from fair_lending.data import CATEGORICAL_FEATURES, NUMERIC_FEATURES, LENDER_FEATURES


def make_preprocessor(native_categories=False):
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if not native_categories:
        numeric_steps.extend([
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
    encoder = (
        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        if native_categories else
        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)
    )
    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), NUMERIC_FEATURES),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing", keep_empty_features=True)),
            ("encoder", encoder),
        ]), CATEGORICAL_FEATURES),
        # fit_transform cross-fits training rows. transform uses only fitted
        # training outcomes; unseen lenders receive the training prior.
        ("lender", TargetEncoder(target_type="binary", cv=5, shuffle=True, random_state=42), LENDER_FEATURES),
    ], sparse_threshold=0, verbose_feature_names_out=False)


def make_candidates(seed=42):
    classifiers = {
        "dummy": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1500, random_state=seed),
        "decision_tree": DecisionTreeClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=160, n_jobs=1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=500, early_stopping=True, random_state=seed,
            categorical_features=list(range(len(NUMERIC_FEATURES), len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))),
        ),
    }
    spaces = {
        "dummy": {},
        "logistic_regression": {"classifier__C": [0.1, 1.0, 10.0], "classifier__class_weight": [None, "balanced"]},
        "decision_tree": {
            "classifier__max_depth": [6, 12, None], "classifier__min_samples_leaf": [20, 100],
            "classifier__class_weight": [None, "balanced"],
        },
        "random_forest": {
            "classifier__max_depth": [12, None], "classifier__min_samples_leaf": [5, 20],
            "classifier__class_weight": [None, "balanced_subsample"],
        },
        "hist_gradient_boosting": {
            "classifier__learning_rate": [0.05, 0.1], "classifier__max_leaf_nodes": [31, 63],
            "classifier__min_samples_leaf": [20, 100], "classifier__l2_regularization": [0.0, 1.0],
            "classifier__class_weight": [None, "balanced"],
        },
    }
    return {
        name: (Pipeline([
            ("preprocessor", make_preprocessor(native_categories=name == "hist_gradient_boosting")),
            ("classifier", classifier),
        ]), spaces[name]) for name, classifier in classifiers.items()
    }
