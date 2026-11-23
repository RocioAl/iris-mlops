import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

model = joblib.load("models/champion.joblib")

ref_df = pd.read_csv("data/reference_with_labels.csv")
curr_df = pd.read_csv("data/current_with_labels.csv")

# Predicciones y probabilidades en Referencia
ref_preds = model.predict(ref_df[FEATURES])
ref_probs = model.predict_proba(ref_df[FEATURES])

# Predicciones y probabilidades en Actual
curr_preds = model.predict(curr_df[FEATURES])
curr_probs = model.predict_proba(curr_df[FEATURES])

acc_ref = accuracy_score(ref_df["species"], ref_preds)
f1_ref = f1_score(ref_df["species"], ref_preds, average="macro")
auc_ref = roc_auc_score(ref_df["species"], ref_probs, multi_class="ovr")

acc_curr = accuracy_score(curr_df["species"], curr_preds)
f1_curr = f1_score(curr_df["species"], curr_preds, average="macro")
auc_curr = roc_auc_score(curr_df["species"], curr_probs, multi_class="ovr")

print("=== Comparación de Rendimiento del Modelo ===")
print(f"Accuracy  -> Referencia: {acc_ref:.4f} | Actual: {acc_curr:.4f}")
print(f"F1-score  -> Referencia: {f1_ref:.4f} | Actual: {f1_curr:.4f}")
print(f"ROC-AUC   -> Referencia: {auc_ref:.4f} | Actual: {auc_curr:.4f}")

# Actividad 7: Regla de alerta por caída de ROC-AUC
threshold = 0.10

print("\n=== Evaluación de Alerta ===")
if auc_ref - auc_curr > threshold:
    print(f"ALERTA: revisar rendimiento (caída de ROC-AUC = {auc_ref - auc_curr:.4f} > {threshold:.2f})")
else:
    print(f"Rendimiento dentro del umbral (caída de ROC-AUC = {auc_ref - auc_curr:.4f} <= {threshold:.2f})")
