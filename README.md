# EcoTime — Le meilleur moment pour consommer

Projet universitaire de BUT3 Informatique — Intelligence artificielle (TP5 et TP7).

EcoTime est une application web qui aide à choisir quand utiliser un appareil électrique en France afin de minimiser ses émissions estimées de CO₂. Elle prévoit l'intensité carbone de l'électricité sur 24 heures et peut prendre en compte la météo pour le séchage extérieur du linge après un lavage. Un assistant en français interroge ces fonctions grâce au Tool use.

## Fonctionnalités

- Prévisions SARIMA : 48 demi-heures, graphique et statistiques (minimum, maximum, moyenne).
- Optimisation d'un cycle selon sa durée et sa consommation en kWh, avec contrainte météo facultative.
- Assistant Qwen3 via Ollama : choix d'outils, validation des paramètres, exécution Python et réponse en français.
- Visualisation des arguments et des résultats des outils dans Streamlit.
- Comparaison expérimentale des modèles prédictifs et des configurations du LLM.

## Installation et démarrage

### Prérequis

- Python (utiliser de préférence la version et les dépendances de l'environnement validé lors du développement), Git et Ollama.
- Connexion Internet pour télécharger les données, les dépendances et le modèle Qwen3, puis pour les données RTE et Open-Meteo.
- Mémoire suffisante pour Qwen3 1.7B et SARIMA. Sous Windows, WSL est possible ; conserver de préférence l'environnement virtuel sur le système de fichiers Linux.

Cloner ce dépôt depuis son adresse GitHub, puis se placer dans sa racine (le dossier contenant `app.py`). Sous Linux/WSL :

```bash
python3 -m venv ~/venvs/ecotime
source ~/venvs/ecotime/bin/activate
python -m pip install -r requirements.txt
python -m pip check
cp .env.example .env
```

Si `requirements-lock.txt` a été fourni et vérifié pour la même version de Python et le même système, utiliser ce fichier à la place de `requirements.txt` pour retrouver les versions de l'expérience.

Installer [Ollama](https://ollama.com/download) puis, dans un terminal :

```bash
ollama serve
```

Si le serveur est déjà actif, ne pas démarrer une deuxième instance. Dans un autre terminal :

```bash
ollama pull qwen3:1.7b
ollama list
curl http://localhost:11434/api/tags
```

Le fichier `.env` doit contenir :

```dotenv
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_BASE_URL=http://localhost:11434/v1/
```

Aucune clé API de LLM n'est nécessaire avec Ollama. Le fichier `.env` ne doit pas être publié. Le client compatible OpenAI utilise une valeur factice `ollama`, et non un secret.

### Préparer les données et entraîner les modèles

Si les fichiers générés ne sont pas fournis, exécuter ces commandes à la racine du dépôt, dans cet ordre :

```bash
python -m src.collect_data
python -m src.preprocessing
python -m src.features
python -m src.baselines
python -m src.train_sarima
python -m src.train
```

Les scripts reconstruisent les données historiques et les modèles `models/sarima.pkl` et `models/xgboost.joblib`. Les notebooks d'exploration, de préparation et de modélisation permettent de reproduire les analyses et la comparaison finale (`reports/results/final_metrics.csv`).

Ne charger que des fichiers pickle/joblib de confiance. En cas d'incompatibilité de versions lors du chargement, revenir à l'environnement d'entraînement ou régénérer les modèles avec l'environnement retenu, puis vérifier les métriques.

Vérifier SARIMA avant de lancer l'application :

```bash
python -c "from src.predict import load_model; load_model(); print('SARIMA OK')"
```

### Lancer l'application web

Avec Ollama démarré et l'environnement Python activé :

```bash
python -m streamlit run app.py --server.fileWatcherType none
```

Ouvrir <http://localhost:8501>. Le serveur est local ; la publication du dépôt GitHub ne déploie pas l'application sur Internet. Aucun réentraînement ne doit être effectué à chaque interaction : le modèle sauvegardé est chargé et mis en cache, puis son état est actualisé avec les observations récentes sans réestimation de ses paramètres (`refit=False`).

### Utiliser le terminal

```bash
python -m src.predict
python -m src.recommendation --duration 120 --energy 0.8
python -m src.weather --city Belfort --hours 6
python -m src.tools
python -m src.agent
```

Exemple de demande : « Quand lancer une machine de 2 heures qui consomme 800 Wh ? »

## Architecture

```mermaid
flowchart TD
    U[Utilisateur] --> S[Streamlit]
    S --> P[Prévisions et optimisation - TP5]
    S --> A[Agent Qwen3 / Ollama - TP7]
    A --> T[Validation et exécution des outils]
    T --> P
    T --> W[Open-Meteo]
    P --> M[SARIMA sauvegardé]
    P --> R[RTE éCO2mix]
    T -->|Résultat JSON| A
    A -->|Réponse et trace| S
```

```text
app.py                     Interface Streamlit
src/
  collect_data.py          Collecte historique RTE
  preprocessing.py         Nettoyage des séries temporelles
  features.py              Variables calendaires et retards
  baselines.py             Modèles de référence
  train_sarima.py          Entraînement SARIMA
  train.py                 Entraînement XGBoost
  predict.py               Prévisions à partir du modèle sauvegardé
  recommendation.py        Optimisation des créneaux
  weather.py               API Open-Meteo et critères de séchage
  tools.py                 Interfaces et schémas JSON des outils
  agent.py                 Connexion Ollama et boucle d'exécution
  evaluate_agent.py        Expérimentation du Tool use
  validate_sarima.py       Validation temporelle indépendante
notebooks/                 Exploration, préparation, modélisation
data/                      Données brutes, traitées et d'évaluation
models/                    Modèles générés localement
reports/                   Graphiques et résultats expérimentaux
tests/                     Tests unitaires
```

## Données, sources et licences

| Données | Source | Licence / attribution |
| --- | --- | --- |
| Historique national 2024–2025 ; validation 2026 | [RTE éCO2mix — consolidé et définitif](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) | [Licence Ouverte v2.0 – Etalab](https://www.etalab.gouv.fr/licence-ouverte-open-licence/) ; RTE / ODRÉ |
| Mesures récentes | [RTE éCO2mix — temps réel](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/) | Licence Ouverte v2.0 ; RTE / ODRÉ |
| Prévisions météorologiques | [Open-Meteo Forecast API](https://open-meteo.com/en/docs) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) ; Open-Meteo et fournisseurs de modèles météo, voir [licences](https://open-meteo.com/en/license) |
| Géocodage | [Open-Meteo Geocoding API](https://open-meteo.com/en/docs/geocoding-api) | Données [GeoNames](https://www.geonames.org/) sous CC BY, attribution GeoNames et Open-Meteo |
| Questions et critères d'évaluation | `data/evaluation/questions.json` | Jeu rédigé pour le projet avec assistance IA, à relire et valider par les auteurs |

Le champ RTE utilisé est `taux_co2` (gCO₂/kWh), associé aux émissions de la production électrique française. Les séries sont régularisées au pas de 30 minutes en UTC. Les horaires sont affichés dans le fuseau Europe/Paris. Les mesures manquantes sont traitées sans interpolation à partir du futur. Les prévisions dérivées et agrégations sont produites par EcoTime à partir des sources ci-dessus.

Le modèle [Qwen3 1.7B](https://ollama.com/library/qwen3:1.7b) est distribué sous [Apache 2.0](https://ollama.com/library/qwen3:1.7b/blobs/d18a5cc71b84). Les licences des données et du modèle ne constituent pas une licence du code original du projet. Respecter les [conditions d'utilisation d'Open-Meteo](https://open-meteo.com/en/terms) ; l'API gratuite est destinée à l'usage non commercial dans ses limites.

## Notion 1 — Séries temporelles (TP5)

### Méthode

L'objectif est de prévoir les 48 prochaines demi-heures. Les données historiques 2024–2025 sont divisées chronologiquement : 80 % pour l'apprentissage, 20 % pour la comparaison. Les variables de retard et les statistiques glissantes sont construites uniquement avec les observations antérieures au point prédit.

Six méthodes sont comparées : persistance, moyenne historique, persistance journalière, persistance hebdomadaire, SARIMA et XGBoost. SARIMA utilise une différenciation saisonnière journalière de période 48 suivie d'un ARMA(1,1) sur la série différenciée. XGBoost utilise notamment des variables calendaires, des retards et des statistiques glissantes. À 24 heures, ses prévisions sont récursives.

La MAE (erreur absolue moyenne) et la RMSE (racine de l'erreur quadratique moyenne) sont exprimées en gCO₂/kWh. La RMSE pénalise davantage les grandes erreurs. R² mesure l'amélioration par rapport à une référence moyenne sur les observations évaluées et peut être négatif.

### Résultats de l'expérience initiale

Source : fichier `xgboost_metrics.csv` de la comparaison initiale (valeurs arrondies à quatre décimales).

| Modèle | MAE 30 min | RMSE 30 min | R² 30 min | MAE 24 h | RMSE 24 h | R² 24 h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Persistance | 0,7041 | 1,3932 | 0,9787 | 6,1064 | 8,9753 | 0,1140 |
| XGBoost | 0,7618 | 1,2086 | 0,9840 | 4,6011 | 7,6106 | 0,3629 |
| SARIMA | 1,0145 | 1,5612 | 0,9733 | 4,5240 | 6,9183 | 0,4735 |
| Persistance journalière | 4,6927 | 7,4360 | 0,3946 | 4,6912 | 7,4369 | 0,3917 |
| Persistance hebdomadaire | 6,9723 | 10,3909 | -0,1821 | 6,9503 | 10,3585 | -0,1802 |
| Moyenne historique | 8,1426 | 9,8213 | -0,0561 | 8,1311 | 9,8057 | -0,0576 |

Nombre d'observations communes : 7 009 à 30 minutes et 7 002 à 24 heures.

À 30 minutes, la persistance minimise la MAE, tandis que XGBoost minimise la RMSE. À 24 heures, SARIMA obtient la plus faible MAE, soit une réduction d'environ 3,56 % par rapport à la persistance journalière. SARIMA est donc retenu pour l'application dont l'horizon est de 24 heures.

Ce résultat est issu du jeu ayant servi à sélectionner le modèle et n'est pas une estimation finale indépendante. La validation complémentaire utilise les données de janvier 2026 et des fenêtres glissantes de 14 jours, sans réentraînement :

```bash
python -m src.validate_sarima
```

Résultats de la validation indépendante : **à compléter après exécution** à partir de `reports/results/sarima_validation_2026_metrics.csv`. Ne pas confondre ces résultats avec ceux de la sélection initiale.

### Optimisation

Pour chaque créneau possible, le programme calcule l'intensité moyenne pondérée par la durée de chaque intervalle. Les émissions estimées sont le produit de cette moyenne et de l'énergie consommée. Le meilleur créneau minimise cette valeur sous les contraintes demandées. Le premier créneau disponible sert de référence pour les économies estimées. Les conditions de séchage sont évaluées après la fin du cycle ; si aucun créneau compatible n'existe, l'application retourne une recommandation carbone seule en signalant l'absence de créneau météo favorable.

## Notion 2 — Tool use (TP7)

Le LLM Qwen3 1.7B est exécuté localement avec Ollama. Le prompt système décrit le rôle d'EcoTime, les unités, les limitations et les règles contre l'invention de données. Le modèle sélectionne les outils via leurs descriptions JSON Schema :

| Outil | Arguments | Fonction |
| --- | --- | --- |
| `get_carbon_forecast` | `hours` | Prévisions carbone sur 1 à 24 heures |
| `get_recommendation` | `duration_minutes`, `energy_kwh`, `city` et `drying_hours` facultatifs | Meilleur créneau, éventuellement avec séchage extérieur |
| `get_weather` | `city`, `hours` | Prévisions météo sur 1 à 48 heures |

Python vérifie les noms et arguments autorisés, exécute les fonctions et transmet les résultats JSON au LLM. La boucle est bornée et les appels identiques sont mis en cache par question. Le modèle n'exécute pas de code arbitraire. Les traces restent consultables dans l'application.

### Expérience mesurée

Protocole prévu : 30 questions annotées réparties en six catégories, trois configurations (90 conversations), même modèle, même prompt initial, même température et mêmes données figées, sans historique entre questions. Le programme enregistre les réponses, appels et durées ; les réponses sont ensuite évaluées manuellement selon les critères annotés.

| Configuration | Outils disponibles | Taux de réussite | Hallucinations | Temps moyen |
| --- | --- | --- | --- | --- |
| A | Aucun | À mesurer | À mesurer | À mesurer |
| B | Carbone uniquement | À mesurer | À mesurer | À mesurer |
| C | Carbone et météo | À mesurer | À mesurer | À mesurer |

Un premier test manuel de sélection de l'outil `get_recommendation` avec 120 minutes et 0,8 kWh a réussi. Il ne suffit pas à valider la qualité globale du LLM. Les résultats complets n'ont pas encore été communiqués ; remplacer les cellules ci-dessus uniquement par les mesures effectives.

```bash
python -m src.evaluate_agent snapshot
python -m src.evaluate_agent run --ids Q01,Q17,Q26 --output reports/results/tool_use_pilot.csv
python -m src.evaluate_agent run
# Annoter reussite, hallucination et limites_ok dans le CSV
python -m src.evaluate_agent summary
```

Conserver le même `snapshot.json` et les mêmes réglages pour toutes les configurations. Ne pas mélanger des résultats issus de différents prompts, limites de tokens ou modes de raisonnement. Consigner le nombre réel de questions communes et les échecs (y compris les timeouts). Si le protocole est réduit pour des raisons matérielles, documenter les identifiants retenus et utiliser les mêmes cas dans les trois configurations.

Les taux de sélection et d'arguments corrects sont calculés automatiquement sur les cas évaluables. Les taux de réussite et d'hallucinations reposent sur les annotations manuelles (0/1). Les dénominateurs doivent être indiqués. Les temps sont mesurés sur la machine locale, avec des données figées, et ne représentent pas nécessairement les latences réseau en production.

## Tests et validation

```bash
python -m unittest discover -s tests -v
```

Les tests unitaires couvrent la recommandation, la météo, la validation des outils, la boucle du LLM et l'évaluation. Les mocks permettent de tester sans interroger les API ni Ollama. Compléter le bilan réel des tests et vérifier manuellement les quatre sections Streamlit.

État des validations finales : **à compléter** avec le rapport des tests, les résultats de janvier 2026 et l'expérience complète du Tool use.

## Limites

- Les prévisions sont incertaines, notamment à long horizon, et les performances de SARIMA peuvent varier selon la période.
- L'intensité carbone de production nationale n'est pas une mesure des émissions marginales évitées ni de l'empreinte complète de l'électricité consommée.
- L'optimisation suppose une puissance constante pendant le cycle ; les appareils réels peuvent avoir des profils variables.
- Les règles de séchage sont heuristiques et ne garantissent pas que le linge sera sec. La météo peut évoluer.
- Le modèle local Qwen3 1.7B peut choisir un mauvais outil, mal interpréter un résultat ou produire une hallucination.
- Des lenteurs et des timeouts Ollama ont été rencontrés pendant les essais. L'exécution dépend du matériel ; un environnement Python incohérent peut aussi empêcher le chargement du modèle sauvegardé.
- Les API externes peuvent être indisponibles. L'expérience du LLM porte sur un nombre limité de questions et un instantané météo de Belfort ; les annotations comportent une part de subjectivité.

## Références pédagogiques

- [Cours et TP d'intelligence artificielle — BUT3](https://github.com/davidlaiymani/IA_BUT3) : TP5 (séries temporelles), TP7 (LLM et outils).
- [Streamlit](https://docs.streamlit.io/), [statsmodels](https://www.statsmodels.org/), [XGBoost](https://xgboost.readthedocs.io/), [Ollama](https://docs.ollama.com/).

Projet réalisé avec assistance IA pour la programmation et la documentation ; les choix techniques et les résultats doivent être compris et validés par les auteurs.
