
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. CHARGEMENT DU DATASET
# ==========================================

project_dir = Path(__file__).resolve().parent.parent

csv_file = project_dir / "dataset" / "cold_plate_dataset.csv"

df = pd.read_csv(csv_file)

print("========== DATASET INFORMATION ==========")

print("\nDimensions :", df.shape)

print("\nColonnes :")
print(df.columns.tolist())

print("\nPremières lignes :")
print(df.head())

# ==========================================
# 2. VERIFICATION DES DONNEES
# ==========================================

print("\n========== DATA QUALITY ==========")

print("\nValeurs manquantes :")
print(df.isnull().sum())

print("\nDoublons :")
print(df.duplicated().sum())

print("\nStatistiques :")
print(df.describe())

# ==========================================
# 3. STATISTIQUES DES VARIABLES
# ==========================================

features = [
    "temp_center",
    "temp_edge",
    "temp_support",
    "temp_air"
]

target = "temp_center_future_60s"

print("\n========== TEMPERATURE STATISTICS ==========")

for col in features + [target]:
    print(f"\n{col}")
    print("Minimum :", df[col].min())
    print("Maximum :", df[col].max())
    print("Moyenne :", df[col].mean())

# ==========================================
# 4. CREATION DU DOSSIER GRAPHIQUES
# ==========================================

output_dir = project_dir / "dataset" / "eda"
output_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 5. HISTOGRAMMES
# ==========================================

df[features + [target]].hist(
    figsize=(12, 8),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribution des températures")
plt.tight_layout()

plt.savefig(output_dir / "temperature_distributions.png")
plt.show()

# ==========================================
# 6. MATRICE DE CORRELATION
# ==========================================

correlation = df[features + [target]].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    vmin=-1,
    vmax=1
)

plt.title("Matrice de corrélation des températures")
plt.tight_layout()

plt.savefig(output_dir / "correlation_matrix.png")
plt.show()

# ==========================================
# 7. EVOLUTION THERMIQUE
# ==========================================

# Sélection d'un scénario
episode = df[df["episode_id"] == 0].sort_values("time_s")

plt.figure(figsize=(12, 6))

plt.plot(
    episode["time_s"],
    episode["temp_center"],
    label="Centre actuel"
)

plt.plot(
    episode["time_s"],
    episode["temp_edge"],
    label="Bord"
)

plt.plot(
    episode["time_s"],
    episode["temp_support"],
    label="Support"
)

plt.plot(
    episode["time_s"],
    episode["temp_air"],
    label="Air"
)

plt.xlabel("Temps (secondes)")
plt.ylabel("Température (°C)")
plt.title("Evolution thermique du plateau")
plt.legend()
plt.grid()

plt.tight_layout()

plt.savefig(output_dir / "thermal_evolution.png")
plt.show()

# ==========================================
# 8. TEMPERATURE ACTUELLE VS FUTURE
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["temp_center"],
    df[target],
    alpha=0.3
)

plt.xlabel("Température centrale actuelle (°C)")
plt.ylabel("Température centrale après 60s (°C)")

plt.title("Température actuelle vs température future")
plt.grid()

plt.tight_layout()

plt.savefig(output_dir / "current_vs_future.png")
plt.show()

# ==========================================
# 9. VERIFICATION DE LA CIBLE
# ==========================================

difference = df[target] - df["temp_center"]

print("\n========== TARGET ANALYSIS ==========")

print("Augmentation moyenne après 60s :",
      difference.mean(), "°C")

print("Augmentation minimale :",
      difference.min(), "°C")

print("Augmentation maximale :",
      difference.max(), "°C")

print("\nPourcentage de prédictions futures supérieures :",
      (difference > 0).mean() * 100, "%")

# ==========================================
# 10. FIN
# ==========================================

print("\n========== EDA COMPLETE ==========")

print("Graphiques enregistrés dans :", output_dir)
