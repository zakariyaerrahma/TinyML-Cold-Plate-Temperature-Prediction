# TinyML Cold Plate – Prédiction de température sur ESP32
## 1. Présentation du projet

Dans ce projet, j'ai travaillé sur la conception d'un système TinyML capable de prédire la température future d'une plaque froide (*Cold Plate*) à partir de plusieurs températures mesurées dans son environnement.

L'objectif est de développer un modèle de Machine Learning léger, de le convertir au format TensorFlow Lite INT8 et de l'intégrer sur un ESP32 afin de réaliser des prédictions directement sur un système embarqué.

Le modèle utilise quatre paramètres en entrée :

- `temp_center` : température au centre de la plaque.
- `temp_edge` : température au bord de la plaque.
- `temp_support` : température du support.
- `temp_air` : température de l'air.

La sortie du modèle correspond à la température prédite au centre de la plaque dans 60 secondes.

## 2. Architecture du système

Le projet est organisé autour de plusieurs étapes :

1. Génération et exploration du dataset thermique.
2. Prétraitement des données et normalisation.
3. Entraînement d'un réseau de neurones.
4. Évaluation du modèle sur des données de test.
5. Conversion du modèle au format TensorFlow Lite.
6. Quantification INT8 pour réduire sa taille.
7. Intégration du modèle dans le programme ESP32.
8. Simulation et tests avec Wokwi.
9. Collecte, analyse et visualisation des résultats.

## 3. Technologies utilisées

- Python
- TensorFlow / Keras
- TensorFlow Lite
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- C / C++
- PlatformIO
- ESP32
- Wokwi
- VS Code

## 4. Dataset et préparation des données

J'ai utilisé un dataset thermique synthétique contenant plusieurs variables liées à la température de la plaque froide.

La variable cible est :

`temp_center_future_60s`

Avant l'entraînement, j'ai effectué les opérations suivantes :

- Exploration et analyse du dataset.
- Séparation des données en ensembles d'entraînement, de validation et de test.
- Normalisation des variables avec StandardScaler.
- Utilisation de `episode_id` pour séparer les épisodes entre les différents ensembles et éviter les fuites de données.

La répartition utilisée est :

| Ensemble | Nombre d'échantillons |
|---|---:|
| Entraînement | 15 120 |
| Validation | 2 160 |
| Test | 4 320 |
| **Total** | **21 600** |

## 5. Entraînement du modèle

Pour réaliser la prédiction, j'ai développé un réseau de neurones avec Keras.

L'architecture utilisée est composée de :

- Une couche Dense de 16 neurones avec activation ReLU.
- Une couche Dense de 8 neurones avec activation ReLU.
- Une couche de sortie Dense de 1 neurone.

J'ai utilisé l'optimiseur Adam avec un taux d'apprentissage de 0.001 et la fonction de perte Mean Squared Error (MSE).

L'entraînement utilise également Early Stopping pour éviter un entraînement inutile et conserver les meilleurs poids du modèle.

Le meilleur modèle a été obtenu après 46 époques.

## 6. Évaluation du modèle

Après l'entraînement, j'ai évalué le modèle sur l'ensemble de test.

Les résultats obtenus sont :

| Métrique | Résultat |
|---|---:|
| MAE | 0.101 °C |
| MSE | 0.0246 |
| RMSE | 0.157 °C |
| R² | 0.99938 |

Ces résultats montrent que le modèle reproduit très bien les valeurs cibles du dataset synthétique utilisé pour l'entraînement et l'évaluation.

## 7. Conversion et quantification INT8

Pour intégrer le modèle dans un système embarqué, je l'ai converti au format TensorFlow Lite.

J'ai également appliqué une quantification INT8 afin de réduire la taille du modèle et de faciliter son exécution sur un ESP32.

Comparaison des résultats :

| Métrique | Float32 | INT8 |
|---|---:|---:|
| MAE | 0.101 °C | 0.162 °C |
| RMSE | 0.157 °C | 0.226 °C |
| Taille du modèle | 2 788 octets | 2 544 octets |

La quantification permet une réduction de taille d'environ 8.75 %, avec une légère augmentation de l'erreur de prédiction.

## 8. Intégration sur ESP32

Après la conversion, j'ai généré un fichier `model_data.h` contenant les données du modèle quantifié.

J'ai ensuite intégré ce fichier dans le projet PlatformIO.

Le programme C++ effectue les opérations suivantes :

1. Lecture des quatre entrées analogiques.
2. Conversion des valeurs ADC en températures.
3. Normalisation des températures.
4. Quantification des entrées en INT8.
5. Exécution du modèle TensorFlow Lite.
6. Déquantification de la sortie.
7. Affichage de la température prédite.
8. Mesure du temps d'inférence.

Le système utilise quatre potentiomètres dans Wokwi pour simuler les différentes entrées analogiques.

## 9. Simulation avec Wokwi

J'ai utilisé Wokwi pour tester le fonctionnement du modèle sur un ESP32 simulé.

Les quatre potentiomètres permettent de modifier les températures d'entrée et d'observer l'évolution des prédictions.

Exemple de résultat obtenu :

| Paramètre | Valeur |
|---|---:|
| Température centre | 40.97 °C |
| Température bord | 40.22 °C |
| Température support | 56.69 °C |
| Température air | 25.93 °C |
| Température prédite dans 60 s | 45.01 °C |
| Temps d'inférence | 785 µs |

Le modèle fonctionne correctement dans la simulation et produit des prédictions lorsque les valeurs des potentiomètres changent.

## 10. Analyse des résultats Wokwi

J'ai développé des scripts Python pour enregistrer et analyser les résultats de la simulation.

Les mesures sont sauvegardées dans :

`results/wokwi_tests_us.csv`

Les scripts permettent de calculer les statistiques des températures d'entrée, des prédictions et du temps d'inférence.

Avec les trois mesures enregistrées, j'ai obtenu :

- Temps d'inférence minimal : 785 µs.
- Temps d'inférence maximal : 786 µs.
- Temps d'inférence moyen : 785.33 µs.
- Température prédite moyenne : 39.67 °C.

J'ai également généré trois graphiques :

- `input_temperatures.png` : évolution des températures d'entrée.
- `predictions.png` : évolution des températures prédites.
- `inference_time.png` : temps d'inférence pour chaque test.

Les graphiques sont disponibles dans le dossier `results/graphs/`.

## 11. Structure du projet

```text
TinyML_Cold_Plate/
│
├── dataset/
│   └── cold_plate_dataset.csv
│
├── models/
│   ├── cold_plate_model.keras
│   ├── cold_plate_float32.tflite
│   ├── cold_plate_int8.tflite
│   ├── metrics.json
│   ├── quantization_metrics.json
│   └── scaler.json
│
├── training/
│   ├── generate_dataset.py
│   ├── explore_dataset.py
│   ├── train_model.py
│   ├── convert_tflite.py
│   ├── convert_to_header.py
│   └── inspect_model.py
│
├── results/
│   ├── wokwi_tests_us.csv
│   └── graphs/
│       ├── input_temperatures.png
│       ├── predictions.png
│       └── inference_time.png
│
├── esp32_project/
│   ├── include/
│   │   ├── model_data.h
│   │   └── model_config.h
│   ├── src/
│   │   └── main.cpp
│   ├── platformio.ini
│   ├── diagram.json
│   └── wokwi.toml
│
├── save_wokwi_results.py
├── analyze_wokwi_results.py
├── plot_wokwi_results.py
└── README.md
```

## 12. Installation et exécution

### Créer l'environnement Python

```bash
python -m venv .venv
```

Sous Windows PowerShell :

```powershell
.\.venv\Scripts\Activate.ps1
```

Installer les bibliothèques nécessaires :

```bash
pip install tensorflow numpy pandas scikit-learn matplotlib
```

### Entraîner le modèle

Depuis le dossier principal :

```bash
python training/train_model.py
```

### Convertir le modèle

```bash
python training/convert_tflite.py
```

### Générer le fichier C++ du modèle

```bash
python training/convert_to_header.py
```

### Compiler le projet ESP32

```powershell
cd esp32_project
python -m platformio run
```

La simulation peut ensuite être lancée avec Wokwi en utilisant le projet ESP32.

### Analyser les résultats

Depuis le dossier principal :

```powershell
python analyze_wokwi_results.py
```

### Générer les graphiques

```powershell
python plot_wokwi_results.py
```

## 13. Limites et perspectives

Ce projet m'a permis de découvrir les différentes étapes du développement d'une application TinyML, depuis la préparation des données jusqu'à l'intégration d'un modèle quantifié sur un système embarqué.

Cependant, certaines limites doivent être prises en compte :

- Le dataset utilisé est synthétique et ne représente pas encore des mesures physiques réelles.
- Les potentiomètres de Wokwi simulent les entrées analogiques, mais ne représentent pas de véritables capteurs thermiques.
- La simulation ne permet pas de valider le comportement thermique réel d'une plaque froide.
- Le temps d'inférence mesuré dans Wokwi doit être confirmé sur une carte ESP32 physique.

Pour améliorer ce travail, les prochaines étapes pourraient être :

- Collecter des données avec de véritables capteurs de température.
- Tester le modèle sur une vraie carte ESP32.
- Comparer les prédictions avec les températures réellement observées après 60 secondes.
- Étudier d'autres architectures TinyML pour améliorer les performances.
- Optimiser davantage la mémoire et le temps d'exécution.

## 14. Conclusion

À travers ce projet, j'ai pu mettre en pratique les concepts de Machine Learning embarqué et découvrir le processus complet de déploiement d'un modèle sur un microcontrôleur.

J'ai notamment travaillé sur la préparation des données, l'entraînement d'un réseau de neurones, la quantification INT8, l'intégration en C++ et la simulation avec Wokwi.

Ce projet constitue une première expérience pratique dans le domaine du TinyML et de l'intelligence artificielle embarquée.
