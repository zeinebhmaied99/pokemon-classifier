import pandas as pd
import json
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

# ==========================
# Charger les données
# ==========================

df = pd.read_csv("clean_data.csv")

# ==========================
# Features et Target
# ==========================

FEATURES = [
    "height",
    "weight",
    "base_experience",
    "hp",
    "attack",
    "defense",
    "special_attack",
    "special_defense",
    "speed"
]

TARGET = "primary_type"

X = df[FEATURES]
y = df[TARGET]

# ==========================
# Encoder le target
# ==========================

le = LabelEncoder()
y_encoded = le.fit_transform(y)

# ==========================
# Train/Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ==========================
# Standardisation
# ==========================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================
# Modèles
# ==========================

models = {
    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            random_state=42
        )
}

results = {}

best_model = None
best_name = ""
best_f1 = 0

# ==========================
# Entraînement
# ==========================

for name, model in models.items():

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, predictions)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\n====================")
    print(name)
    print("====================")

    print("Accuracy :", accuracy)
    print("Precision :", precision)
    print("Recall :", recall)
    print("F1 Score :", f1)

    results[name] = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_name = name
        best_predictions = predictions

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=range(len(le.classes_))
)

# ==========================
# Feature Importance
# ==========================

if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_.tolist()
else:
    importances = []

# ==========================
# Sauvegarde
# ==========================

joblib.dump(best_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

with open("model_metrics.json", "w") as f:

    json.dump({

        "all_model_results": results,

        "best_model": best_name,

        "confusion_matrix": cm.tolist(),

        "class_labels": le.classes_.tolist(),

        "feature_importance": importances,

        "features": FEATURES

    }, f, indent=4)

print("\n==========================")
print("Meilleur modèle :", best_name)
print("Tous les fichiers ont été enregistrés.")