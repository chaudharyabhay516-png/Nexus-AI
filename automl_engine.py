

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from sklearn.dummy import DummyClassifier, DummyRegressor

from sklearn.linear_model import (
    LogisticRegression,
    Ridge
)

from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score
)


def run_automl(data, target, features, task, ordered=False):

    data = data[features + [target]].drop_duplicates()
    data = data.dropna(subset=[target]).copy()

    X = data[features].copy()

    if task == "Classification":
        y = data[target].astype(str)

        if y.nunique() < 2 or y.nunique() > 20:
            raise ValueError("Select a target with 2 to 20 classes.")

        if y.value_counts().min() < 10:
            raise ValueError("Each class needs at least 10 records.")

    else:
        y = pd.to_numeric(data[target], errors="coerce")
        valid = y.notna() & np.isfinite(y)

        X = X.loc[valid]
        y = y.loc[valid]

    if len(X) < 50:
        raise ValueError("Dataset needs at least 50 usable rows.")

    numeric = X.select_dtypes(include=np.number).columns.tolist()

    categorical = [
        col for col in X.columns
        if col not in numeric
    ]

    for col in numeric:
        X[col] = X[col].replace(
            [np.inf, -np.inf], np.nan
        ).astype(float)

    for col in categorical:
        X[col] = X[col].astype("string").fillna("(missing)").astype(str)

    if ordered:

        n = len(X)
        a = int(n * 0.60)
        b = int(n * 0.80)

        X_train, y_train = X.iloc[:a], y.iloc[:a]
        X_val, y_val = X.iloc[a:b], y.iloc[a:b]
        X_test, y_test = X.iloc[b:], y.iloc[b:]

        if task == "Classification":
            if set(y_train) != set(y):
                raise ValueError("Training data must contain all classes.")

    else:

        stratify = y if task == "Classification" else None

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=0.40,
            random_state=42,
            stratify=stratify
        )

        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=0.50,
            random_state=42,
            stratify=(
                y_temp if task == "Classification" else None
            )
        )

    preprocessor = ColumnTransformer([
        (
            "numeric",
            make_pipeline(
                SimpleImputer(strategy="median"),
                StandardScaler()
            ),
            numeric
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                max_categories=30
            ),
            categorical
        )
    ])

    if task == "Classification":

        models = {
            "Baseline": DummyClassifier(
                strategy="most_frequent"
            ),
            "Logistic Regression": LogisticRegression(
                max_iter=1000
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=60,
                random_state=42,
                n_jobs=2
            )
        }

    else:

        models = {
            "Baseline": DummyRegressor(strategy="median"),

            "Ridge Regression": Ridge(solver="lsqr"),

            "Random Forest": RandomForestRegressor(
                n_estimators=60,
                random_state=42,
                n_jobs=2
            )
        }

    results = []
    trained = {}

    for name, model in models.items():

        pipeline = make_pipeline(
            clone(preprocessor),
            model
        )

        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_val)

        if task == "Classification":

            score = f1_score(
                y_val, pred,
                average="macro",
                zero_division=0
            )

            results.append({
                "Model": name,
                "F1 Score": score,
                "Accuracy": accuracy_score(y_val, pred)
            })

        else:

            results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_val, pred),
                "R2 Score": r2_score(y_val, pred)
            })

        trained[name] = pipeline

    leaderboard = pd.DataFrame(results)

    if task == "Classification":
        leaderboard = leaderboard.sort_values(
            "F1 Score", ascending=False
        )
    else:
        leaderboard = leaderboard.sort_values("MAE")

    best_name = leaderboard.iloc[0]["Model"]

    best_model = clone(trained[best_name])

    best_model.fit(
        pd.concat([X_train, X_val]),
        pd.concat([y_train, y_val])
    )

    pred = best_model.predict(X_test)

    if task == "Classification":

        final = {
            "Model": best_name,
            "Accuracy": accuracy_score(y_test, pred),
            "F1 Score": f1_score(
                y_test, pred,
                average="macro",
                zero_division=0
            )
        }

    else:

        final = {
            "Model": best_name,
            "MAE": mean_absolute_error(y_test, pred),
            "R2 Score": r2_score(y_test, pred)
        }

    return leaderboard, final