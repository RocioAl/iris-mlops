import joblib
import pandas as pd

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

model = joblib.load("models/champion.joblib")

reference = pd.read_csv("data/reference.csv")
current = pd.read_csv("data/current.csv")

# Probabilidad de clase positiva/objetivo (ej. Iris virginica = clase 2) y clase predicha
reference["pred_class"] = model.predict(reference[FEATURES])
reference["prob_virginica"] = model.predict_proba(reference[FEATURES])[:, 2]

current["pred_class"] = model.predict(current[FEATURES])
current["prob_virginica"] = model.predict_proba(current[FEATURES])[:, 2]

print("=== Resumen de Probabilidades (Referencia) ===")
print(reference["prob_virginica"].describe())
print("\nDistribución de clases predichas (Referencia):")
print(reference["pred_class"].value_counts().sort_index())

print("\n=== Resumen de Probabilidades (Actual / Current) ===")
print(current["prob_virginica"].describe())
print("\nDistribución de clases predichas (Actual / Current):")
print(current["pred_class"].value_counts().sort_index())
