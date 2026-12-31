import os
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, precision_recall_curve)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from preprocessing import build_preprocessor, find_outliers, load_data

OUTLIER_COLS = ["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"]


def remove_outliers(X, y):
    """Drop outlier rows (used on training data only)."""
    mask = np.zeros(len(X), dtype=bool)
    for col in OUTLIER_COLS:
        mask |= find_outliers(X, col).to_numpy()
    return X[~mask], y[~mask]


def cross_validate(pipe, X, y, drop_outliers):
    """Return a probability for each row from a model that never saw it."""
    probs = np.zeros(len(X))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, val_idx in folds.split(X, y):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        if drop_outliers:
            X_tr, y_tr = remove_outliers(X_tr, y_tr)
        model = clone(pipe).fit(X_tr, y_tr)
        probs[val_idx] = model.predict_proba(X.iloc[val_idx])[:, 1]
    return probs


df = load_data()
X, y = df.drop(columns="Attrition"), df["Attrition"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(n_estimators=200, learning_rate=0.05,
                             max_depth=3, random_state=42),
}

best = None
for name, model in models.items():
    for drop in [False, True]:
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        probs = cross_validate(pipe, X_train, y_train, drop)
        score = average_precision_score(y_train, probs)
        acc = accuracy_score(y_train, (probs >= 0.5).astype(int))
        print(f"{name:20} outliers removed={drop!s:5} "
              f"accuracy={acc:.1%} PR-AUC={score:.3f}")
        if best is None or score > best["score"]:
            best = {"name": name, "pipe": pipe, "drop": drop,
                    "score": score, "probs": probs}

# Pick the probability cut-off that gives the best F1 score
precision, recall, thresholds = precision_recall_curve(y_train, best["probs"])
f1 = 2 * precision * recall / (precision + recall + 1e-9)
threshold = float(thresholds[np.argmax(f1[:-1])])

X_fit, y_fit = X_train, y_train
if best["drop"]:
    X_fit, y_fit = remove_outliers(X_train, y_train)
best["pipe"].fit(X_fit, y_fit)

test_probs = best["pipe"].predict_proba(X_test)[:, 1]
test_preds = (test_probs >= threshold).astype(int)
accuracy = accuracy_score(y_test, test_preds)

print("\nBest model:", best["name"], "| threshold:", round(threshold, 2))
print(f"Test accuracy: {accuracy:.1%}")
print(f"Accuracy if everyone is predicted to stay: {1 - y_test.mean():.1%}")
print("Test PR-AUC:", round(average_precision_score(y_test, test_probs), 3))
print(classification_report(y_test, test_preds))

os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": best["pipe"], "threshold": threshold,
             "name": best["name"], "accuracy": float(accuracy)},
            "models/classifier.joblib")
print("Saved to models/classifier.joblib")