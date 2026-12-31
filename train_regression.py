import os
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from preprocessing import build_preprocessor, find_outliers, load_data

# Salary is the target; attrition isn't a pay factor
EXCLUDE = ["MonthlyIncome", "Attrition"]

df = load_data()
X, y = df.drop(columns=EXCLUDE), df["MonthlyIncome"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)


def fit_model(pipe, X_part, y_part, drop_outliers):
    """Fit a copy of the pipeline, optionally without salary outliers."""
    if drop_outliers:
        keep = ~find_outliers(y_part.to_frame(), "MonthlyIncome")
        X_part, y_part = X_part[keep], y_part[keep]
    return clone(pipe).fit(X_part, y_part)


models = {
    "Ridge": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(n_estimators=300, learning_rate=0.05,
                            max_depth=3, random_state=42),
}

best = None
folds = KFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    for drop in [False, True]:
        pipe = Pipeline([("prep", build_preprocessor(X_train)), ("model", model)])
        errors = []
        for tr, val in folds.split(X_train):
            fitted = fit_model(pipe, X_train.iloc[tr], y_train.iloc[tr], drop)
            errors.append(mean_absolute_error(
                y_train.iloc[val], fitted.predict(X_train.iloc[val])))
        mae = np.mean(errors)
        print(f"{name:20} outliers removed={drop!s:5} MAE={mae:.0f}")
        if best is None or mae < best["mae"]:
            best = {"name": name, "pipe": pipe, "drop": drop, "mae": mae}

final = fit_model(best["pipe"], X_train, y_train, best["drop"])
preds = final.predict(X_test)
test_mae = mean_absolute_error(y_test, preds)
print("\nBest model:", best["name"])
print("Test MAE:", round(test_mae), "| R2:", round(r2_score(y_test, preds), 3))

os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": final, "mae": float(test_mae), "name": best["name"],
             "features": X.columns.tolist()}, "models/regressor.joblib")
print("Saved to models/regressor.joblib")