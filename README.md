# Rain Prediction in Paris

Prédiction de pluie à J+1 à Paris à partir de données météorologiques Open-Meteo, avec comparaison de modèles de machine learning, interprétation des résultats, suivi des expériences avec MLflow et interface de démonstration sous Streamlit.

![Application Streamlit](screenshot.png)

## Project Overview

Ce projet répond à une question simple : peut-on prédire s'il pleuvra demain à Paris à partir des conditions météo observées aujourd'hui et de l'historique récent ?

Le dépôt contient :

- un notebook complet d'analyse et d'entraînement ;
- une application Streamlit pour la démonstration ;
- les artefacts exportés pour l'inférence ;
- un rapport LaTeX ;
- les figures générées pour l'analyse et la présentation.

## Repository Contents

```text
files/
├── Rain_Prediction_Paris_COMPLET.ipynb
├── app_streamlit.py
├── rapport.tex
├── README.md
├── requirements.txt
├── .gitignore
├── screenshot.png
├── paris_weather_daily.csv
├── best_model.pkl
├── scaler.pkl
├── feature_columns.pkl
├── optimal_threshold.pkl
├── train_medians.pkl
├── model_metrics.json
└── figures/
```

## Data Source

Le projet repose sur deux endpoints Open-Meteo :

- `Archive API` pour l'historique utilisé dans le notebook ;
- `Forecast API` pour l'application Streamlit.

Zone étudiée :

- Paris, France
- latitude : `48.85`
- longitude : `2.35`

Après préparation, le jeu de données utilisé dans le notebook contient :

- `3742` observations journalières ;
- `51` variables explicatives ;
- `1` cible binaire : `RainTomorrow`.

## Method

La démarche suivie est la suivante :

1. récupération des données horaires Open-Meteo ;
2. agrégation journalière et création de variables météo ;
3. construction de la cible `RainTomorrow` ;
4. split chronologique :
   - train : `2016-01-01` à `2024-12-31`
   - test : `2025-01-01` à `2026-03-30`
5. entraînement et comparaison des modèles ;
6. validation croisée temporelle avec `TimeSeriesSplit` ;
7. optimisation d'hyperparamètres avec Optuna ;
8. interprétation avec SHAP ;
9. export des artefacts pour l'application ;
10. suivi des expériences avec MLflow.

## Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- XGBoost + Optuna
- Random Forest + Optuna
- XGBoost + Optuna + calibration

## Test Results

Les métriques ci-dessous proviennent du fichier `model_metrics.json` généré par le notebook.

| Model | Accuracy | F1-Score | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| XGBoost (Optuna+Cal) | 0.7577 | 0.7773 | **0.8435** | **0.1631** |
| XGBoost (Optuna) | 0.7599 | **0.7780** | 0.8414 | 0.1643 |
| RF (Optuna) | 0.7577 | 0.7718 | 0.8355 | 0.1652 |
| Logistic Regression | **0.7621** | 0.7741 | 0.8345 | 0.1680 |
| Random Forest | 0.7555 | 0.7748 | 0.8345 | 0.1674 |
| XGBoost | 0.7489 | 0.7711 | 0.8312 | 0.1862 |
| Decision Tree | 0.7048 | 0.7197 | 0.6917 | 0.2630 |

Key takeaways:

- le meilleur modèle en évaluation globale est `XGBoost (Optuna+Cal)` ;
- le meilleur `F1-score` est obtenu par `XGBoost (Optuna)` ;
- la régression logistique reste très compétitive ;
- la qualité des variables construites joue un rôle majeur.

## Exported Artifacts

Le notebook exporte les fichiers suivants :

- `best_model.pkl`
- `scaler.pkl`
- `feature_columns.pkl`
- `optimal_threshold.pkl`
- `train_medians.pkl`
- `model_metrics.json`

Important :

- le meilleur modèle en comparaison finale est `XGBoost (Optuna+Cal)` ;
- le modèle exporté dans `best_model.pkl` pour Streamlit est `XGBoost (Optuna)` réentraîné sur le train.

## Streamlit Application

L'application `app_streamlit.py` propose cinq vues :

1. `Prédiction demain`
2. `Météo actuelle`
3. `Historique 30 jours`
4. `Performances modèles`
5. `À propos`

Elle combine :

- les données Open-Meteo ;
- les artefacts exportés par le notebook ;
- les métriques de `model_metrics.json`.

## Figures

Les figures suivantes sont disponibles dans le dossier `figures/` :

- distribution de la cible ;
- évolution temporelle ;
- corrélations ;
- matrices de confusion ;
- courbes ROC / PR ;
- seuil optimal ;
- SHAP et PDP.

Exemples :

![ROC / PR](figures/roc_pr_curves.png)
![SHAP](figures/shap_beeswarm.png)

## Environment Setup

### Recommended Python Version

Utiliser de préférence :

- Python `3.11`
- ou Python `3.12`

Éviter Python `3.14` pour ce projet, notamment si vous souhaitez exécuter la partie TensorFlow.

### macOS Setup

Si Python 3.11 n'est pas déjà installé :

```bash
brew install python@3.11
```

Créer ensuite un environnement virtuel :

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### Generic Setup

Si `python3.11` est déjà disponible :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

### Optional TensorFlow Setup

La partie principale du projet fonctionne sans TensorFlow. Si vous voulez tester le volet RNN :

```bash
pip install tensorflow
```

Sur Mac Apple Silicon :

```bash
pip install tensorflow-macos tensorflow-metal
```

## Running the Project

### 1. Launch the Notebook

```bash
jupyter notebook Rain_Prediction_Paris_COMPLET.ipynb
```

Puis :

- sélectionner le bon kernel Python ;
- exécuter les cellules dans l'ordre ;
- générer les figures et les artefacts.

### 2. Launch Streamlit

```bash
streamlit run app_streamlit.py
```

Ouvrir ensuite :

- [http://localhost:8501](http://localhost:8501)

### 3. Launch MLflow

```bash
mlflow ui
```

Puis ouvrir :

- [http://127.0.0.1:5000](http://127.0.0.1:5000)

## MLOps Scope

Le projet inclut une première couche MLOps :

- tracking local des expériences avec MLflow ;
- export des artefacts de production ;
- séparation entre entraînement et inférence ;
- application Streamlit qui recharge les artefacts générés par le notebook.

Ce n'est pas une infrastructure industrielle complète, mais une base propre et cohérente pour un projet académique ou de portfolio.

## Upload to GitHub

Depuis le dossier du projet :

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repository>.git
git push -u origin main
```

### Create the Repository on GitHub

1. Aller sur GitHub.
2. Cliquer sur `New repository`.
3. Choisir un nom clair, par exemple `rain-prediction-paris`.
4. Ne pas initialiser le dépôt avec un autre `README` si vous poussez celui-ci.
5. Copier l'URL du dépôt et l'utiliser dans `git remote add origin ...`.

### After the First Push

Vérifier que :

- le `README.md` s'affiche correctement ;
- `screenshot.png` apparaît en haut de la page ;
- les images du dossier `figures/` se chargent correctement ;
- les fichiers inutiles ne sont pas présents grâce au `.gitignore`.

## Presentation Angle

Pour présenter le projet de manière claire :

- expliquer d'abord le problème métier ;
- montrer que la validation est temporelle et non aléatoire ;
- insister sur le rôle du feature engineering ;
- comparer un modèle simple et un modèle plus avancé ;
- conclure avec Streamlit et MLflow pour montrer la continuité entre analyse et démonstration.
