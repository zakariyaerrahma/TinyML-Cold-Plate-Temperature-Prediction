import csv
import os

base_dir = os.path.dirname(os.path.abspath(__file__))
output_file = os.path.join(base_dir, "results", "wokwi_tests_us.csv")

os.makedirs(os.path.dirname(output_file), exist_ok=True)

print("Colle les lignes CSV de Wokwi.")
print("Tape FIN sur une ligne seule pour terminer.")

count = 0

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "temp_center",
        "temp_edge",
        "temp_support",
        "temp_air",
        "predicted_temp_60s",
        "inference_us"
    ])

    while True:
        line = input()

        if line.strip() == "FIN":
            break

        if line.startswith("CSV,"):
            values = line.strip().split(",")[1:]

            if len(values) == 6:
                writer.writerow(values)
                count += 1
                print("Enregistre :", values)
            else:
                print("Ligne ignoree : format invalide.")

print(f"\n{count} mesures enregistrees.")
print("Fichier sauvegarde :", output_file)
