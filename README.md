# Rain Prediction in Paris

Projet de machine learning appliqué à la prédiction de pluie à J+1 à Paris, construit à partir des données météo Open-Meteo, avec un notebook d'analyse complet, une application Streamlit de démonstration et une première couche MLOps via MLflow.

## Vue d'ensemble

L'objectif du projet est de répondre à une question simple :

> Peut-on prédire s'il pleuvra demain à Paris à partir des données météo disponibles aujourd'hui ?

Le projet couvre :

- l'exploration et la préparation des données météorologiques ;
- l'entraînement de plusieurs modèles de classification ;
- la comparaison des performances sur un split chronologique ;
- l'interprétation des prédictions avec SHAP ;
- l'export des artefacts pour une application Streamlit ;
- le suivi des expériences avec MLflow.

## Points forts du projet

- Validation temporelle cohérente avec un vrai cas de prévision.
- Comparaison de plusieurs familles de modèles : Logistic Regression, Decision Tree, Random Forest, XGBoost.
- Optimisation des hyperparamètres avec Optuna.
- Interprétation des résultats avec SHAP et Partial Dependence Plots.
- Application Streamlit à 5 pages.
- Export d'artefacts et suivi des runs via MLflow.

## Structure du dépôt

```text
files/
├── Rain_Prediction_Paris_COMPLET.ipynb   # Notebook principal
├── app_streamlit.py                      # Application Streamlit
├── rapport.tex                           # Rapport LaTeX
├── README.md                             # Documentation GitHub
├── requirements.txt                      # Dépendances Python
├── .gitignore                            # Fichiers à ignorer par Git
├── screenshot.png                        # Capture de l'application
├── paris_weather_daily.csv               # Dataset journalier agrégé
├── best_model.pkl                        # Modèle exporté pour l'app
├── scaler.pkl                            # Scaler entraîné sur le train
├── feature_columns.pkl                   # Liste ordonnée des 51 features
├── optimal_threshold.pkl                 # Seuil optimal de classification
├── train_medians.pkl                     # Médianes du train
├── model_metrics.json                    # Métriques exportées pour Streamlit
├── confusion_matrix.json                 # Résumé de la confusion matrix
├── mlruns/                               # Tracking MLflow local
└── figures/                              # Figures générées depuis le notebook
```

## Données

Les données proviennent de deux sources Open-Meteo :

- `Archive API` pour l'entraînement et l'analyse historique ;
- `Forecast API` pour l'application Streamlit et la démonstration en temps réel.

Coordonnées utilisées :

- Paris, France
- Latitude : `48.85`
- Longitude : `2.35`

Après agrégation et préparation :

- `3742` jours
- `52` colonnes
- `51` variables explicatives
- `1` cible binaire : `RainTomorrow`

## Pipeline de modélisation

Le notebook suit la logique suivante :

1. Récupération des données météo horaires.
2. Agrégation journalière et création de variables météo utiles.
3. Construction de la cible `RainTomorrow`.
4. Split chronologique :
   - Train : `2016-01-01` à `2024-12-31`
   - Test : `2025-01-01` à `2026-03-30`
5. Entraînement des modèles de base.
6. Validation croisée temporelle avec `TimeSeriesSplit`.
7. Optimisation Optuna pour XGBoost et Random Forest.
8. Calibration probabiliste et recherche du seuil optimal.
9. Export des artefacts pour Streamlit.
10. Logging des expériences avec MLflow.

## Résultats principaux

Les métriques ci-dessous proviennent de `model_metrics.json`, exporté depuis le notebook.

| Modèle | Accuracy | F1-Score | ROC-AUC | Brier |
|---|---:|---:|---:|---:|
| XGBoost (Optuna+Cal) | 0.7577 | 0.7773 | **0.8435** | **0.1631** |
| XGBoost (Optuna) | 0.7599 | **0.7780** | 0.8414 | 0.1643 |
| RF (Optuna) | 0.7577 | 0.7718 | 0.8355 | 0.1652 |
| Logistic Regression | **0.7621** | 0.7741 | 0.8345 | 0.1680 |
| Random Forest | 0.7555 | 0.7748 | 0.8345 | 0.1674 |
| XGBoost | 0.7489 | 0.7711 | 0.8312 | 0.1862 |
| Decision Tree | 0.7048 | 0.7197 | 0.6917 | 0.2630 |

Points de lecture importants :

- Le meilleur modèle en évaluation est `XGBoost (Optuna+Cal)` en ROC-AUC et Brier.
- Le meilleur F1-score est obtenu par `XGBoost (Optuna)`.
- La régression logistique reste très compétitive malgré sa simplicité.
- Cela montre que le `feature engineering` et la validation temporelle jouent un rôle majeur.

## Modèle exporté pour l'application

Il faut distinguer deux choses :

- le meilleur modèle en comparaison finale : `XGBoost (Optuna+Cal)` ;
- le modèle exporté dans `best_model.pkl` pour l'application : `XGBoost (Optuna)` réentraîné sur le train.

Le seuil optimal sauvegardé dans `optimal_threshold.pkl` est proche de :

```text
0.48
```

## Application Streamlit

L'application `app_streamlit.py` sert de vitrine du projet. Elle propose 5 pages :

1. `Prédiction demain`
2. `Météo actuelle`
3. `Historique 30 jours`
4. `Performances modèles`
5. `À propos`

Elle combine :

- les données Open-Meteo (`forecast` et `archive`) ;
- les artefacts exportés par le notebook ;
- les métriques stockées dans `model_metrics.json`.

## Aperçus visuels

### Interface Streamlit

![Interface Streamlit](screenshot.png)

### Distribution de la cible

![Distribution de la cible](figures/distribution_cible.png)

### Courbes ROC et précision-rappel

![ROC et PR](figures/roc_pr_curves.png)

### Matrices de confusion

![Confusion matrices](figures/confusion_matrices.png)

### Interprétation SHAP

![SHAP](figures/shap_beeswarm.png)

### Seuil optimal

![Seuil optimal](figures/seuil_optimal.png)

Remarque :

- les visuels ci-dessus sont ceux générés automatiquement par le notebook ;
- ils sont prêts à être affichés sur GitHub ;
- `screenshot.png` correspond à une capture de l'application et sert d'aperçu direct du produit final.

## Comment exécuter le projet

### 1. Pré-requis

Environnement recommandé :

- Python `3.11` ou `3.12`
- `pip`
- Jupyter Notebook ou JupyterLab

Attention :

- éviter Python `3.14` pour les parties TensorFlow ;
- la partie RNN/TensorFlow est optionnelle pour faire tourner le pipeline principal ;
- le coeur du projet fonctionne avec les modèles tabulaires et Streamlit.

### 2. Préparer l'environnement

Créer un environnement virtuel :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Si `python3.11` n'est pas disponible sur votre machine, installez-le d'abord puis recommencez. Sur macOS avec Homebrew, par exemple :

```bash
brew install python@3.11
```

Puis :

```bash
/opt/homebrew/bin/python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

Si vous voulez aussi tester la partie TensorFlow/RNN :

```bash
pip install tensorflow
```

Sur Mac Apple Silicon, selon l'environnement :

```bash
pip install tensorflow-macos tensorflow-metal
```

### 4. Exécuter le notebook

```bash
jupyter notebook Rain_Prediction_Paris_COMPLET.ipynb
```

Puis :

- sélectionner le bon kernel Python ;
- exécuter les cellules dans l'ordre ;
- générer les artefacts `.pkl`, `.json`, `mlruns/` et les figures.

### 5. Lancer l'application Streamlit

```bash
streamlit run app_streamlit.py
```

Ouvrir ensuite :

- [http://localhost:8501](http://localhost:8501)

### 6. Ouvrir MLflow

```bash
mlflow ui
```

Puis ouvrir :

- [http://127.0.0.1:5000](http://127.0.0.1:5000)

## Déploiement sur GitHub

Une fois le dépôt prêt localement :

```bash
git init
git add .
git commit -m "Initial project commit"
git branch -M main
git remote add origin https://github.com/<votre-utilisateur>/<nom-du-repo>.git
git push -u origin main
```

Conseils :

- choisis un nom de dépôt clair, par exemple `rain-prediction-paris` ;
- vérifie dans GitHub que le `README.md` s'affiche bien avec les images ;
- si tu modifies plus tard des captures ou des figures, il suffit de faire `git add .`, `git commit`, puis `git push`.

## Comment expliquer le projet à l'oral

Une façon simple et professionnelle de présenter le projet est la suivante :

### 1. Le problème

Nous cherchons à prédire la pluie du lendemain à Paris à partir de données météo ouvertes.

### 2. La donnée

Nous utilisons Open-Meteo, avec des données historiques horaires agrégées au niveau journalier.

### 3. La méthode

Nous construisons des variables météo utiles, nous faisons un split chronologique, puis nous comparons plusieurs modèles.

### 4. Le résultat

XGBoost optimisé est le meilleur modèle global, mais la régression logistique reste très proche, ce qui montre l'importance du feature engineering.

### 5. La valeur ajoutée

Le projet ne s'arrête pas au notebook :

- il comporte une application Streamlit ;
- il exporte des artefacts ;
- il suit les expérimentations avec MLflow.

## MLOps dans le projet

Le projet contient une première couche MLOps :

- tracking local des expériences avec MLflow ;
- export des artefacts de production ;
- séparation entre entraînement et inférence ;
- application qui recharge les artefacts du notebook.

Ce n'est pas encore une infrastructure industrielle complète, mais c'est une base solide et pédagogique pour montrer la continuité entre analyse, modélisation et démonstration applicative.

## Limites actuelles

- Projet centré sur Paris uniquement.
- Données issues principalement d'une seule source.
- Cible binaire, pas de prédiction de quantité de pluie.
- La qualité de l'inférence temps réel dépend de la reconstruction des features côté application.

## Améliorations possibles

- Ajouter des sources de données supplémentaires.
- Étendre la prévision à J+2 / J+3 / J+7.
- Prédire l'intensité des précipitations.
- Renforcer l'automatisation de la chaîne MLOps.
- Ajouter des captures d'écran Streamlit dédiées au README.
