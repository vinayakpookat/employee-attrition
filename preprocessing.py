import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/employee_attrition.csv"
KEEP_COLS = ["Age", "JobRole", "JobLevel", "MonthlyIncome", "OverTime",
             "BusinessTravel", "TotalWorkingYears", "YearsAtCompany",
             "YearsSinceLastPromotion", "JobSatisfaction",
             "WorkLifeBalance", "StockOptionLevel"]


def load_data(path=DATA_PATH):
    """Load only the columns the app needs."""
    df = pd.read_csv(path)[KEEP_COLS + ["Attrition"]]
    df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})
    return df


def build_preprocessor(X):
    """Scale numeric columns and one-hot encode text columns."""
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])


def find_outliers(df, column):
    """Return a True/False mask of outliers using the IQR rule."""
    q1, q3 = df[column].quantile(0.25), df[column].quantile(0.75)
    iqr = q3 - q1
    return (df[column] < q1 - 1.5 * iqr) | (df[column] > q3 + 1.5 * iqr)