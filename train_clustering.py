import os
import joblib
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from preprocessing import load_data

FEATURES = ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany",
            "YearsSinceLastPromotion", "JobSatisfaction", "WorkLifeBalance"]

df = load_data()
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("pca", PCA(n_components=0.85)),
    ("kmeans", KMeans(n_clusters=3, n_init=10, random_state=42)),
])
df["Cluster"] = pipe.fit_predict(df[FEATURES])
left_rate = df.groupby("Cluster")["Attrition"].mean().to_dict()

os.makedirs("models", exist_ok=True)
joblib.dump({"pipeline": pipe, "features": FEATURES,
             "left_rate": left_rate}, "models/clustering.joblib")
print("Share who left in each group:", left_rate)