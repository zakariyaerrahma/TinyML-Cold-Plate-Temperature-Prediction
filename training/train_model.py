
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

import json
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# 1. CONFIGURATION
# ==========================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)

project_dir = Path(__file__).resolve().parent.parent

csv_file = project_dir / "dataset" / "cold_plate_dataset.csv"

models_dir = project_dir / "models"
models_dir.mkdir(exist_ok=True)

# ==========================================
# 2. CHARGEMENT DU DATASET
# ==========================================

df = pd.read_csv(csv_file)

print("========== DATASET ==========")
print("Dimensions :", df.shape)

# Les 4 variables d'entree
FEATURES = [
    "temp_center",
    "temp_edge",
    "temp_support",
    "temp_air"
]

# Variable cible
TARGET = "temp_center_future_60s"

X = df[FEATURES].values.astype(np.float32)
y = df[TARGET].values.astype(np.float32)

groups = df["episode_id"].values

# ==========================================
# 3. SEPARATION TRAIN / TEST
# ==========================================

# 20% des scenarios pour le test
split_test = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=SEED
)

train_val_idx, test_idx = next(
    split_test.split(X, y, groups)
)

# Separation des scenarios train et validation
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
X_val = X[val_idx]
X_test = X[test_idx]

y_train = y[train_idx]
y_val = y[val_idx]
y_test = y[test_idx]

print("\n========== DATA SPLIT ==========")

print("Train :", len(X_train))
print("Validation :", len(X_val))
print("Test :", len(X_test))

print("Episodes train :",
      np.unique(groups[train_idx]))

print("Episodes validation :",
      np.unique(groups[val_idx]))

print("Episodes test :",
      np.unique(groups[test_idx]))

# ==========================================
# 4. NORMALISATION
# ==========================================

scaler = StandardScaler()

# Apprentissage uniquement sur train
X_train_scaled = scaler.fit_transform(X_train)

# Application sur validation et test
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\n========== NORMALISATION ==========")

print("Moyennes :", scaler.mean_)
print("Ecart-types :", scaler.scale_)

# Sauvegarder les parametres
scaler_data = {
    "features": FEATURES,
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist()
}

with open(models_dir / "scaler.json", "w") as f:
    json.dump(scaler_data, f, indent=4)

# ==========================================
# 5. CONSTRUCTION DU RESEAU NEURONAL
# ==========================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(4,)),

    tf.keras.layers.Dense(16, activation="relu"),

    tf.keras.layers.Dense(8, activation="relu"),

    tf.keras.layers.Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

print("\n========== MODEL ARCHITECTURE ==========")

model.summary()

# ==========================================
# 6. ENTRAINEMENT
# ==========================================

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=12,
    restore_best_weights=True
)

history = model.fit(
    X_train_scaled,
    y_train,
    validation_data=(X_val_scaled, y_val),
    epochs=150,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ==========================================
# 7. EVALUATION SUR TEST
# ==========================================

y_pred = model.predict(
    X_test_scaled,
    verbose=0
).flatten()

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== TEST RESULTS ==========")

print(f"MAE  : {mae:.4f} °C")
print(f"MSE  : {mse:.4f} °C²")
print(f"RMSE : {rmse:.4f} °C")
print(f"R2   : {r2:.4f}")

# ==========================================
# 8. SAUVEGARDE DU MODELE
# ==========================================

model.save(models_dir / "cold_plate_model.keras")

print("\nModele sauvegarde : cold_plate_model.keras")

# ==========================================
# 9. GRAPHIQUE LOSS
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(history.history["loss"], label="Train")
plt.plot(history.history["val_loss"], label="Validation")

plt.xlabel("Epochs")
plt.ylabel("MSE")
plt.title("Evolution de la loss")

plt.legend()
plt.grid()

plt.savefig(models_dir / "training_loss.png")
plt.show()

# ==========================================
# 10. GRAPHIQUE PREDICTIONS
# ==========================================

plt.figure(figsize=(7, 6))

plt.scatter(y_test, y_pred, alpha=0.4)

minimum = min(y_test.min(), y_pred.min())
maximum = max(y_test.max(), y_pred.max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    "r--",
    label="Prediction parfaite"
)

plt.xlabel("Temperature reelle (°C)")
plt.ylabel("Temperature predite (°C)")

plt.title("Reel vs Prediction")

plt.legend()
plt.grid()

plt.savefig(models_dir / "prediction_results.png")
plt.show()

# ==========================================
# 11. GRAPHIQUE DES ERREURS
# ==========================================

errors = y_test - y_pred

plt.figure(figsize=(8, 5))

plt.hist(errors, bins=30, edgecolor="black")

plt.xlabel("Erreur (°C)")
plt.ylabel("Frequence")

plt.title("Distribution des erreurs")

plt.grid()

plt.savefig(models_dir / "prediction_errors.png")
plt.show()

# ==========================================
# 12. RESULTATS FINAUX
# ==========================================

results = {
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "R2": float(r2),
    "epochs": len(history.history["loss"]),
    "train_samples": len(X_train),
    "validation_samples": len(X_val),
    "test_samples": len(X_test)
}

with open(models_dir / "metrics.json", "w") as f:
    json.dump(results, f, indent=4)

print("\n========== TRAINING COMPLETE ==========")
print("Fichiers sauvegardes dans :", models_dir)
