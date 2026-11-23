from pathlib import Path
import pandas as pd

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    EVIDENTLY_V07 = True
except ImportError:
    from evidently.report import Report
    from evidently.metric_preset import DataDriftPreset
    EVIDENTLY_V07 = False

reference = pd.read_csv("data/reference.csv")
current = pd.read_csv("data/current.csv")

report = Report([DataDriftPreset()])

Path("reports").mkdir(exist_ok=True)

if EVIDENTLY_V07:
    result = report.run(reference_data=reference, current_data=current)
    result.save_html("reports/data_drift.html")
else:
    report.run(reference_data=reference, current_data=current)
    report.save_html("reports/data_drift.html")

print("Reporte de Data Drift generado exitosamente en: reports/data_drift.html")
