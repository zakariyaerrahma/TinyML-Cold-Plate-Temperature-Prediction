
import csv
import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "results", "wokwi_tests_us.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "results", "graphs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

with open(CSV_FILE, "r", newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

if not rows:
    raise ValueError("Aucune mesure trouvee.")

tests = list(range(1, len(rows) + 1))

center = [float(r["temp_center"]) for r in rows]
edge = [float(r["temp_edge"]) for r in rows]
support = [float(r["temp_support"]) for r in rows]
air = [float(r["temp_air"]) for r in rows]
predictions = [float(r["predicted_temp_60s"]) for r in rows]
inference = [float(r["inference_us"]) for r in rows]

# Graphique 1 : temperatures d'entree
plt.figure(figsize=(10, 5))
plt.plot(tests, center, marker="o", label="Centre")
plt.plot(tests, edge, marker="s", label="Bord")
plt.plot(tests, support, marker="^", label="Support")
plt.plot(tests, air, marker="d", label="Air")
plt.xlabel("Numero du test")
plt.ylabel("Temperature (°C)")
plt.title("Temperatures d'entree - Tests Wokwi")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "input_temperatures.png"), dpi=300)
plt.close()

# Graphique 2 : predictions
plt.figure(figsize=(10, 5))
plt.plot(tests, predictions, marker="o", label="Temperature predite")
plt.xlabel("Numero du test")
plt.ylabel("Temperature predite (°C)")
plt.title("Predictions du modele TinyML")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "predictions.png"), dpi=300)
plt.close()

# Graphique 3 : temps d'inference en microsecondes
plt.figure(figsize=(10, 5))
plt.plot(tests, inference, marker="o", color="purple")
plt.axhline(
    sum(inference) / len(inference),
    linestyle="--",
    label=f"Moyenne : {sum(inference) / len(inference):.2f} µs"
)
plt.xlabel("Numero du test")
plt.ylabel("Temps d'inference (µs)")
plt.title("Temps d'inference ESP32 - Wokwi")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "inference_time.png"), dpi=300)
plt.close()

print("\nGraphiques generes avec succes !")
print("Nombre de tests :", len(rows))
print("Temps moyen :", f"{sum(inference) / len(inference):.2f} µs")
print("Dossier :", OUTPUT_DIR)
print("1. input_temperatures.png")
print("2. predictions.png")
print("3. inference_time.png")
