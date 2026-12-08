
import csv
import os
from statistics import mean

base_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(base_dir, "results", "wokwi_tests_us.csv")

with open(csv_file, "r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if not rows:
    print("Aucune mesure trouvee.")
    raise SystemExit

columns = [
    "temp_center",
    "temp_edge",
    "temp_support",
    "temp_air",
    "predicted_temp_60s",
    "inference_us"
]

print("\n========== TINYML WOKWI ANALYSIS ==========")
print("Nombre de mesures :", len(rows))

for column in columns:
    values = [float(row[column]) for row in rows]

    print(f"\n{column}")
    print(f"  Minimum : {min(values):.2f}")
    print(f"  Maximum : {max(values):.2f}")
    print(f"  Moyenne : {mean(values):.2f}")

print("\nTemps moyen d'inference :",
      f"{mean(float(row['inference_us']) for row in rows):.2f} us")

print("===========================================")
