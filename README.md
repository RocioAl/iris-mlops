# Práctica 9 — Monitoreo de Modelos ML con Evidently AI (Dataset Iris)

Proyecto completo listo para detectar **Data Drift**, **Prediction Drift** y **Performance Degradation** sobre el modelo Champion entrenado con el dataset Iris.

## Ejecución en Windows (CMD de VS Code)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Actividades de la práctica

### Actividad 2 — Explorar datasets
```cmd
python -c "import pandas as pd; a=pd.read_csv('data/reference.csv'); b=pd.read_csv('data/current.csv'); print(a.shape, b.shape)"
```

### Actividad 3 y 4 — Generar reporte de Data Drift con Evidently AI
```cmd
python src/generate_report.py
```
Abre `reports/data_drift.html` en tu navegador para ver qué variables (`petal_length`, `petal_width`) presentan drift estadístico y cuáles (`sepal_width`) permanecen estables.

### Actividad 5 — Monitorear distribución de predicciones
```cmd
python src/prediction_monitor.py
```

### Actividad 6 y 7 — Evaluar deterioro de rendimiento y alertas
```cmd
python src/performance_monitor.py
```
