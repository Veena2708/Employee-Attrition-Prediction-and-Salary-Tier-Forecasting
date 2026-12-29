"""Reproducible, educational evaluation of two classification targets.

Not validated for employment, compensation, hiring, or workforce decisions.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_FEATURES = ("Education", "JoiningYear", "EverBenched", "ExperienceInCurrentDomain")
TASKS = {
    "LeaveOrNot": BASE_FEATURES + ("PaymentTier",),
    "PaymentTier": BASE_FEATURES,
}
EXCLUDED = {"Age", "Gender", "City", "LeaveOrNot_norm", "PaymentTier_norm"}
SEED = 42

def load_dataset(path):
    raw = pd.read_csv(path)
    columns = list(dict.fromkeys([*BASE_FEATURES, "PaymentTier", "LeaveOrNot"]))
    missing = set(columns) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = raw.drop_duplicates().reset_index(drop=True)
    if df[columns].isna().any().any():
        raise ValueError("Missing values in required columns; inspect data before training.")
    return df, {"raw_rows": len(raw), "unique_rows": len(df), "duplicates_removed": len(raw) - len(df)}

def split_task(df, target):
    features = list(TASKS[target])
    assert target not in features and not set(features) & EXCLUDED
    X, y = df[features], df[target]
    # Group exact predictor combinations to avoid memorizing identical profiles
    # across the train/test boundary, even if their labels differ.
    groups = pd.util.hash_pandas_object(X, index=False).to_numpy()
    train, test = next(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED).split(X, y, groups))
    assert set(groups[train]).isdisjoint(groups[test])
    assert set(y.iloc[train]) == set(y.iloc[test]) == set(y)
    return X.iloc[train], X.iloc[test], y.iloc[train], y.iloc[test]

def make_pipeline(features, classifier):
    categorical = [c for c in ("Education", "EverBenched", "PaymentTier") if c in features]
    preprocess = ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), categorical)],
                                  remainder="passthrough")
    return Pipeline([("preprocessing", preprocess), ("classifier", classifier)])

def evaluate_task(df, target):
    X_train, X_test, y_train, y_test = split_task(df, target)
    labels = sorted(df[target].unique().tolist())
    result = {
        "features": list(TASKS[target]),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "labels": labels, "models": {},
    }
    classifiers = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced", n_jobs=1),
    }
    for name, classifier in classifiers.items():
        pipe = make_pipeline(X_train.columns, classifier)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        result["models"][name] = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
            "macro_f1": round(float(f1_score(y_test, pred, average="macro", zero_division=0)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        }
    return result

def evaluate(path):
    df, counts = load_dataset(path)
    return {"data": counts, "split": "StratifiedGroupKFold, 4 splits, first fold held out, seed 42",
            "results": {target: evaluate_task(df, target) for target in TASKS}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(Path(__file__).parent / "Dataset"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    result = evaluate(args.data)
    output = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
