"""
train_model.py
Loads mess feedback data from SQLite, trains 3 classification models,
evaluates them, and saves the best-performing model as best_model.pkl.
"""

import sqlite3
import pandas as pd
import joblib
import json
import os
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, mean_squared_error
)
import numpy as np

# ─── Load Data ───────────────────────────────────────────────────────────────
conn = sqlite3.connect("mess_feedback.db")
df = pd.read_sql_query("SELECT * FROM mess_feedback", conn)
conn.close()

# Drop metadata columns if present
df = df.drop(columns=[c for c in ["id", "created_at"] if c in df.columns])

X = df.drop("Overall_Satisfaction", axis=1)
y = df["Overall_Satisfaction"]

categorical_cols = X.columns.tolist()

# ─── Preprocessor ────────────────────────────────────────────────────────────
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
])

# ─── Define Models ───────────────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# ─── Train/Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ─── Train & Evaluate ────────────────────────────────────────────────────────
results = {}
trained_pipelines = {}

label_map = {"Satisfied": 1, "Not Satisfied": 0}
y_test_num = y_test.map(label_map)

print("\n" + "="*60)
print("       MESS FEEDBACK MODEL TRAINING REPORT")
print("="*60)

for name, clf in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf)
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_pred_num = pd.Series(y_pred).map(label_map)

    acc = accuracy_score(y_test, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test_num, y_pred_num)))
    report = classification_report(y_test, y_pred, output_dict=True)

    results[name] = {
        "accuracy": round(acc, 4),
        "rmse": round(rmse, 4),
        "report": report
    }
    trained_pipelines[name] = pipeline

    print(f"\n📊 {name}")
    print(f"   Accuracy : {acc:.4f}")
    print(f"   RMSE     : {rmse:.4f}")
    print(classification_report(y_test, y_pred))

# ─── Select Best Model ───────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["accuracy"])
best_pipeline = trained_pipelines[best_name]

print("="*60)
print(f"✅ Best Model: {best_name}")
print(f"   Accuracy : {results[best_name]['accuracy']}")
print(f"   RMSE     : {results[best_name]['rmse']}")
print("="*60)

# ─── Save Artifacts ──────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

joblib.dump(best_pipeline, "models/best_model.pkl")

# Save model metadata for the dashboard
metadata = {
    "best_model": best_name,
    "accuracy": results[best_name]["accuracy"],
    "rmse": results[best_name]["rmse"],
    "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "training_samples": len(X_train),
    "test_samples": len(X_test),
    "all_results": {
        k: {"accuracy": v["accuracy"], "rmse": v["rmse"]}
        for k, v in results.items()
    }
}

with open("models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print("\n💾 Saved: models/best_model.pkl")
print("💾 Saved: models/model_metadata.json")
print("\nRetraining complete!")
