from pathlib import Path

project_dir = Path(__file__).resolve().parent.parent

model_path = project_dir / "models" / "cold_plate_int8.tflite"
output_dir = project_dir / "esp32_project" / "include"
output_path = output_dir / "model_data.h"

if not model_path.exists():
    raise FileNotFoundError(f"Modèle introuvable : {model_path}")

output_dir.mkdir(parents=True, exist_ok=True)

model_data = model_path.read_bytes()

with open(output_path, "w") as f:
    f.write("#pragma once\n")
    f.write("#include <cstdint>\n\n")
    f.write("alignas(16) const unsigned char cold_plate_model[] = {\n")

    for i, byte in enumerate(model_data):
        if i % 12 == 0:
            f.write("    ")

        f.write(f"0x{byte:02X}, ")

        if i % 12 == 11:
            f.write("\n")

    f.write("\n};\n\n")
    f.write(
        "const unsigned int cold_plate_model_len = "
        "sizeof(cold_plate_model);\n"
    )

print("Modèle converti avec succès !")
print("Taille :", len(model_data), "octets")
print("Fichier :", output_path)