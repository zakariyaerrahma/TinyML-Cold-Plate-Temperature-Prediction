
import numpy as np
import pandas as pd
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

np.random.seed(42)

N_EPISODES = 40
DURATION = 600       # Durée de chaque simulation en secondes
DT = 1               # Pas de temps : 1 seconde
HORIZON = 60          # Prédiction à +60 secondes

all_data = []

# ==========================================
# 2. GENERATION DES SCENARIOS
# ==========================================

for episode in range(N_EPISODES):

    # Conditions initiales aléatoires
    temp_air = np.random.uniform(18, 30)
    temp_support = np.random.uniform(35, 65)

    temp_center = np.random.uniform(4, 12)
    temp_edge = np.random.uniform(5, 14)

    center_history = []
    edge_history = []
    support_history = []
    air_history = []

    # ======================================
    # 3. SIMULATION THERMIQUE
    # ======================================

    for t in range(DURATION):

        # Enregistrement des températures
        center_history.append(temp_center)
        edge_history.append(temp_edge)
        support_history.append(temp_support)
        air_history.append(temp_air)

        # Evolution de la température du centre
        d_center = (
            0.003 * (temp_edge - temp_center)
            + 0.006 * (temp_support - temp_center)
            + 0.001 * (temp_air - temp_center)
        )

        # Evolution de la température du bord
        d_edge = (
            0.004 * (temp_center - temp_edge)
            + 0.008 * (temp_support - temp_edge)
            + 0.002 * (temp_air - temp_edge)
        )

        # Mise à jour des températures
        temp_center += d_center * DT
        temp_edge += d_edge * DT

    # ======================================
    # 4. CREATION DE LA CIBLE A +60 SECONDES
    # ======================================

    for t in range(DURATION - HORIZON):

        all_data.append({
            "episode_id": episode,
            "time_s": t,

            "temp_center": center_history[t],
            "temp_edge": edge_history[t],
            "temp_support": support_history[t],
            "temp_air": air_history[t],

            "temp_center_future_60s":
                center_history[t + HORIZON]
        })


# ==========================================
# 5. CREATION DU DATASET
# ==========================================

df = pd.DataFrame(all_data)

# Mélanger les lignes
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# ==========================================
# 6. EXPORT CSV
# ==========================================

project_dir = Path(__file__).resolve().parent.parent
dataset_dir = project_dir / "dataset"
dataset_dir.mkdir(exist_ok=True)

output_file = dataset_dir / "cold_plate_dataset.csv"

df.to_csv(output_file, index=False)

# ==========================================
# 7. AFFICHAGE DES RESULTATS
# ==========================================

print("\n========== DATASET GENERATED ==========")

print("Nombre de lignes :", len(df))
print("Nombre de colonnes :", len(df.columns))

print("\nAperçu du dataset :")
print(df.head())

print("\nStatistiques descriptives :")
print(df.describe())

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nFichier sauvegardé :", output_file)

print("\n========== GENERATION COMPLETE ==========")
