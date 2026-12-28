"""Train the wildfire risk model.

Steps:
1. Load clean data.
2. Split into train (80%) and a held-out test set (20%).
3. Build a Pipeline: preprocessing (impute + scale + one-hot) -> model.
4. GridSearchCV with 5-fold cross-validation picks the best model + settings.
5. Evaluate the best pipeline ONCE on the test set.
6. Save the model and the results.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, WEATHER_FEATURES, load_data

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "wildfire_model.joblib"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42


def build_pipeline(numeric_features=NUMERIC_FEATURES, categorical_features=CATEGORICAL_FEATURES):
    """Preprocessing + model in one object."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    steps = [("num", numeric, numeric_features)]
    if categorical_features:
        steps.append(("cat", categorical, categorical_features))
    preprocess = ColumnTransformer(steps)
    return Pipeline([
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(random_state=RANDOM_STATE)),  # GridSearch swaps this
    ])


# The search tries three kinds of model, each with a few settings.
PARAM_GRID = [
    {   # K-Nearest Neighbors: looks at the most similar days in the training data
        "model": [KNeighborsClassifier()],
        "model__n_neighbors": [5, 11, 21],
        "model__weights": ["uniform", "distance"],
    },
    {   # Random Forest: many decision trees that vote
        "model": [RandomForestClassifier(random_state=RANDOM_STATE)],
        "model__n_estimators": [300],
        "model__max_depth": [5, 10, None],
        "model__min_samples_leaf": [1, 3, 5],
    },
    {   # Gradient Boosting: trees built one after another, each fixing the last one's mistakes
        "model": [HistGradientBoostingClassifier(random_state=RANDOM_STATE)],
        "model__learning_rate": [0.05, 0.1],
        "model__max_depth": [3, 6],
        "model__max_iter": [200],
    },
]


MODELS = {
    "KNeighborsClassifier": lambda: KNeighborsClassifier(),
    "RandomForestClassifier": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    "HistGradientBoostingClassifier": lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}


def split_data(df):
    """The same 80/20 split every time (fixed random_state)."""
    return train_test_split(df[FEATURES], df[TARGET], test_size=0.2, stratify=df[TARGET], random_state=RANDOM_STATE)


def refit_best(metrics):
    """Rebuild the winning pipeline from reports/metrics.json without running the whole search.

    The web app uses this if the saved model file can't be loaded (for example a
    different scikit-learn version on the server). Takes a few seconds.
    """
    pipe = build_pipeline()
    pipe.set_params(model=MODELS[metrics["best_model"]](), **metrics["best_params"])
    X_train, _, y_train, _ = split_data(load_data())
    return pipe.fit(X_train, y_train)


def accuracy_by_continent(continents, y_true, y_pred):
    """Test accuracy for each continent: {continent: {"n": samples, "accuracy": ...}}."""
    table = {}
    frame = pd.DataFrame({"c": continents.values, "t": y_true.values, "p": y_pred})
    for name, part in frame.groupby("c"):
        table[name] = {"n": len(part), "accuracy": round(float((part["t"] == part["p"]).mean()), 4)}
    return dict(sorted(table.items(), key=lambda kv: -kv[1]["n"]))


def train(verbose=True):
    df = load_data()
    # Held-out test set: the model never sees it during training or tuning.
    X_train, X_test, y_train, y_test = split_data(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Baseline for comparison: the same search using ONLY the weather columns.
    weather_only = GridSearchCV(build_pipeline(WEATHER_FEATURES, []), PARAM_GRID, cv=cv, scoring="f1", n_jobs=-1)
    weather_only.fit(X_train[WEATHER_FEATURES], y_train)

    search = GridSearchCV(
        build_pipeline(),
        PARAM_GRID,
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    # Final evaluation on the test set
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]
    results = {
        "best_model": type(best.named_steps["model"]).__name__,
        # keep numbers as numbers (e.g. 200, not "200"); None stays None
        "best_params": {k: v for k, v in search.best_params_.items() if k != "model"},
        "cv_f1": round(search.best_score_, 4),
        "test_accuracy": round(accuracy_score(y_test, y_pred), 4),
        "test_precision": round(precision_score(y_test, y_pred), 4),
        "test_recall": round(recall_score(y_test, y_pred), 4),
        "test_f1": round(f1_score(y_test, y_pred), 4),
        "test_roc_auc": round(roc_auc_score(y_test, y_prob), 4),
        "weather_only_test_accuracy": round(accuracy_score(y_test, weather_only.predict(X_test[WEATHER_FEATURES])), 4),
        "accuracy_by_continent": accuracy_by_continent(df.loc[X_test.index, "Continent"], y_test, y_pred),
        # rows = true class, columns = predicted class, order [no fire, fire]
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    # Save model and reports
    MODEL_PATH.parent.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    (REPORTS / "metrics.json").write_text(json.dumps(results, indent=2))
    import matplotlib  # imported here so the web app can use this file without matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["no fire", "fire"], cmap="Oranges"
    )
    plt.title("Confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png")
    plt.close()

    if verbose:
        print("Best model:", results["best_model"], results["best_params"])
        print("Cross-validation F1:", results["cv_f1"])
        print("\nTest set report:")
        print(classification_report(y_test, y_pred, target_names=["no fire", "fire"]))
        print(f"Same search with weather columns only: test accuracy {results['weather_only_test_accuracy']:.2f}")
        print("\nTest accuracy by continent:")
        for name, row in results["accuracy_by_continent"].items():
            print(f"  {name:<15} {row['accuracy']:.2f}  ({row['n']} samples)")
        print()
        print(json.dumps(results, indent=2))
        print(f"\nModel saved to {MODEL_PATH}")

    return best, results


if __name__ == "__main__":
    train()
