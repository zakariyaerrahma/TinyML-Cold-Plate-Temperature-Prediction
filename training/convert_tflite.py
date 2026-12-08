
import numpy as np
import pandas as pd
import tensorflow as tf

import json
import time

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42
np.random.seed(SEED)

project_dir = Path(__file__).resolve().parent.parent

csv_file = project_dir / "dataset" / "cold_plate_dataset.csv"

models_dir = project_dir / "models"

# ==========================================
# 2. CHARGEMENT DU MODELE
# ==========================================

keras_file = models_dir / "cold_plate_model.keras"

model = tf.keras.models.load_model(keras_file)

print("Modele Keras charge avec succes")

# ==========================================
# 3. RECONSTRUCTION DES DONNEES TRAIN
# ==========================================

df = pd.read_csv(csv_file)

features = [
    "temp_center",
    "temp_edge",
    "temp_support",
    "temp_air"
]

target = "temp_center_future_60s"

X = df[features].values.astype(np.float32)
y = df[target].values.astype(np.float32)
groups = df["episode_id"].values

# Reproduire exactement la separation du train_model.py
split_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_val_idx, test_idx = next(
    split_test.split(X, y, groups)
)

split_val = GroupShuffleSplit(
    n_splits=1,
    test_size=0.125,
    random_state=SEED
)

train_rel, val_rel = next(
    split_val.split(
        X[train_val_idx],
        y[train_val_idx],
        groups[train_val_idx]
    )
)

train_idx = train_val_idx[train_rel]
val_idx = train_val_idx[val_rel]

X_train = X[train_idx]
X_test = X[test_idx]
y_test = y[test_idx]

# Normalisation identique a l'entrainement
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
X_test_scaled = scaler.transform(X_test).astype(np.float32)

# ==========================================
# 4. CONVERSION FLOAT32
# ==========================================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_float = converter.convert()

float_file = models_dir / "cold_plate_float32.tflite"

with open(float_file, "wb") as f:
    f.write(tflite_float)

print("\nModele Float32 converti")

# ==========================================
# 5. QUANTIFICATION INT8
# ==========================================

converter = tf.lite.TFLiteConverter.from_keras_model(model)

converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Donnees representatives normalisees
def representative_dataset():
    for i in range(min(300, len(X_train_scaled))):
        yield [X_train_scaled[i:i+1].astype(np.float32)]

converter.representative_dataset = representative_dataset

# Operations entierement INT8
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8
]

# Entrees et sorties INT8
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

tflite_int8 = converter.convert()

int8_file = models_dir / "cold_plate_int8.tflite"

with open(int8_file, "wb") as f:
    f.write(tflite_int8)

print("Modele INT8 converti")

# ==========================================
# 6. EVALUATION FLOAT32
# ==========================================

interpreter_float = tf.lite.Interpreter(
    model_path=str(float_file)
)

interpreter_float.allocate_tensors()

input_float = interpreter_float.get_input_details()[0]
output_float = interpreter_float.get_output_details()[0]

predictions_float = []

start = time.perf_counter()

for sample in X_test_scaled:

    interpreter_float.set_tensor(
        input_float["index"],
        sample.reshape(1, 4).astype(np.float32)
    )

    interpreter_float.invoke()

    prediction = interpreter_float.get_tensor(
        output_float["index"]
    )[0][0]

    predictions_float.append(float(prediction))

float_latency = (
    time.perf_counter() - start
) / len(X_test_scaled) * 1000

predictions_float = np.array(predictions_float)

# ==========================================
# 7. EVALUATION INT8
# ==========================================

interpreter_int8 = tf.lite.Interpreter(
    model_path=str(int8_file)
)

interpreter_int8.allocate_tensors()

input_int8 = interpreter_int8.get_input_details()[0]
output_int8 = interpreter_int8.get_output_details()[0]

input_scale, input_zero = input_int8["quantization"]
output_scale, output_zero = output_int8["quantization"]

if input_scale == 0 or output_scale == 0:
    raise ValueError("Parametres de quantification invalides")

predictions_int8 = []

start = time.perf_counter()

for sample in X_test_scaled:

    # Quantification de l'entree
    quantized_input = np.round(
        sample.reshape(1, 4) / input_scale + input_zero
    )

    quantized_input = np.clip(
        quantized_input, -128, 127
    ).astype(np.int8)

    interpreter_int8.set_tensor(
        input_int8["index"],
        quantized_input
    )

    interpreter_int8.invoke()

    # Recuperation de la sortie INT8
    quantized_output = interpreter_int8.get_tensor(
        output_int8["index"]
    )

    # Dequantification vers degres Celsius
    prediction = (
        quantized_output.astype(np.float32) - output_zero
    ) * output_scale

    predictions_int8.append(float(prediction[0][0]))

int8_latency = (
    time.perf_counter() - start
) / len(X_test_scaled) * 1000

predictions_int8 = np.array(predictions_int8)

# ==========================================
# 8. CALCUL DES METRIQUES
# ==========================================

def calculate_metrics(y_true, y_pred):

    mae = mean_absolute_error(y_true, y_pred)

    mse = mean_squared_error(y_true, y_pred)

    rmse = np.sqrt(mse)

    return {
        "MAE_C": float(mae),
        "MSE": float(mse),
        "RMSE_C": float(rmse)
    }

metrics_float = calculate_metrics(
    y_test, predictions_float
)

metrics_int8 = calculate_metrics(
    y_test, predictions_int8
)

# ==========================================
# 9. COMPARAISON DES TAILLES
# ==========================================

size_float = float_file.stat().st_size
size_int8 = int8_file.stat().st_size

reduction = (
    1 - size_int8 / size_float
) * 100

print("\n========== MODEL SIZE ==========")

print(f"Float32 : {size_float} bytes")
print(f"INT8    : {size_int8} bytes")
print(f"Reduction : {reduction:.2f}%")

# ==========================================
# 10. RESULTATS
# ==========================================

print("\n========== FLOAT32 RESULTS ==========")

for name, value in metrics_float.items():
    print(f"{name}: {value:.6f}")

print(f"PC inference latency: {float_latency:.4f} ms/sample")

print("\n========== INT8 RESULTS ==========")

for name, value in metrics_int8.items():
    print(f"{name}: {value:.6f}")

print(f"PC inference latency: {int8_latency:.4f} ms/sample")

print("\n========== QUANTIZATION COMPARISON ==========")

print(
    "MAE difference:",
    metrics_int8["MAE_C"] - metrics_float["MAE_C"]
)

# ==========================================
# 11. SAUVEGARDE DES METRIQUES
# ==========================================

results = {
    "float32": {
        **metrics_float,
        "size_bytes": size_float,
        "pc_latency_ms": float_latency
    },
    "int8": {
        **metrics_int8,
        "size_bytes": size_int8,
        "pc_latency_ms": int8_latency
    },
    "size_reduction_percent": reduction
}

with open(models_dir / "quantization_metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== CONVERSION COMPLETE ==========")
print("Modeles sauvegardes dans :", models_dir)
