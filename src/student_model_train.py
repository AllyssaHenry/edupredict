"""
student_model_train.py
----------------------
Trains a Random Forest classifier on the generated student exam dataset,
evaluates it, and persists the pipeline to models/student_rf.joblib.

Usage
-----
    python src/student_model_train.py
"""

import pathlib
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix,
)
import numpy as np

ROOT = pathlib.Path(__file__).parent.parent
DATA_PATH  = ROOT / "data" / "student_exam.csv"
MODEL_PATH = ROOT / "models" / "student_rf.joblib"
MODEL_PATH.parent.mkdir(exist_ok=True)

FEATURES = [
    "study_hours_per_week",
    "attendance_pct",
    "prev_test_avg",
    "assignment_completion_rate",
    "class_participation_score",
]
TARGET = "pass"

SEED = 42


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(DATA_PATH)
    return df[FEATURES], df[TARGET]


def build_pipeline() -> Pipeline:
    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def evaluate(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    y_pred  = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_proba)
    cm      = confusion_matrix(y_test, y_pred)
    report  = classification_report(y_test, y_pred, target_names=["Fail", "Pass"])

    print("=" * 55)
    print("  Student Exam Performance Predictor — Results")
    print("=" * 55)
    print(f"  Accuracy  : {acc*100:.2f} %")
    print(f"  ROC-AUC   : {auc:.4f}")
    print()
    print("  Confusion Matrix (Fail=0, Pass=1):")
    print(f"    TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TP={cm[1,1]}")
    print()
    print("  Classification Report:")
    print(report)
    print("=" * 55)


def print_feature_importance(pipeline: Pipeline) -> None:
    clf = pipeline.named_steps["clf"]
    importances = clf.feature_importances_
    pairs = sorted(zip(FEATURES, importances), key=lambda x: x[1], reverse=True)
    print("  Feature Importances:")
    for name, imp in pairs:
        bar = "█" * int(imp * 40)
        print(f"    {name:<35} {imp:.4f}  {bar}")
    print("=" * 55)


def main():
    X, y = load_data()
    print(f"Dataset loaded: {len(X)} rows | Pass rate: {y.mean()*100:.1f} %")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )

    pipeline = build_pipeline()

    # 5-fold cross-validation on the training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"CV ROC-AUC   : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Final fit on full training set
    pipeline.fit(X_train, y_train)

    # Evaluation on held-out test set
    evaluate(pipeline, X_test, y_test)
    print_feature_importance(pipeline)

    # Persist
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
