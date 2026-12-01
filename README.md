# 🔌 Le meilleur moment pour consommer

Sujet 16 du projet : **séries temporelles × tool use**.

Un modèle prévoit l'intensité carbone de l'électricité française (g de CO₂ par kWh) pour les 24 prochaines heures. Un agent LLM répond à « quand lancer ma machine à laver ? » en appelant cette prévision et la météo.

## Installation et lancement

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env              # puis mettre sa clé DeepSeek
python entrainement.py            # télécharge les données, entraîne, enregistre modele_co2.joblib (~1 min)
python evaluation_agent.py        # expérience sur l'agent (≈ 40 appels au LLM)
streamlit run app.py              # application complète (prévision, assistant, expériences)
streamlit run chat.py             # mini interface : on pose directement ses questions
```

## Fichiers

| Fichier | Rôle |
|---|---|
| `donnees.py` | téléchargement éCO2mix + Open-Meteo, construction des variables |
| `entrainement.py` | découpage temporel, références, gradient boosting, expérience, sauvegarde du modèle |
| `outils.py` | les 3 fonctions exposées au LLM et leur description JSON Schema |
| `agent.py` | la boucle de l'agent (SDK `openai` + DeepSeek `deepseek-flash`, réglé dans `.env`) |
| `evaluation_agent.py` | l'expérience sur l'agent (questions annotées à la main) |
| `app.py` | l'application Streamlit (prévision, assistant, expériences) |
| `chat.py` | mini interface de discussion avec l'agent |

## Données

| Source | Contenu | Licence |
|---|---|---|
| [éCO2mix national consolidé](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/) (RTE, ODRÉ) | taux de CO₂, 2023 → août 2026, à la demi-heure | Licence Ouverte Etalab 2.0 |
| [éCO2mix national temps réel](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/) (RTE, ODRÉ) | taux de CO₂ depuis sept. 2026, au quart d'heure | Licence Ouverte Etalab 2.0 |
| [Open-Meteo](https://open-meteo.com/) (archive ERA5 + prévisions) | température, vent à 100 m, rayonnement, nuages | CC BY 4.0 |

Les deux séries éCO2mix sont recollées puis moyennées **à l'heure**. La météo est la moyenne de 8 villes (Paris, Lille, Nantes, Lyon, Toulouse, Marseille, Strasbourg, Brest), pour approcher un « climat national ».

## Notion 1 — Séries temporelles (IA prédictive)

**Approche supervisée « directe »** (TP5) : on transforme la série en tableau. Une ligne = (instant d'origine *o*, horizon *h* de 1 à 24 h), la cible = CO₂ à *o + h*. Un **seul** modèle pour tous les horizons : *h* est une variable.

Variables :
- **passé, connu à l'origine** : CO₂ à l'origine, 3 h avant, moyenne des 24 dernières heures, CO₂ à la même heure la veille ;
- **calendrier de l'heure cible** : heure, jour de la semaine, mois (heure de Paris) ;
- **météo à l'heure cible** : vent (→ éolien), rayonnement (→ solaire), température (→ chauffage, donc centrales à gaz), nuages, et leur évolution depuis l'origine.

Modèle : `HistGradientBoostingRegressor` (scikit-learn). Pas de mélange passé/futur : apprentissage avant le **1er juin 2026**, test du 1er juin au 24 novembre 2026 (découpage temporel, jamais aléatoire).

### Expérience : la météo aide-t-elle ? Bat-on les références naïves ?

MAE sur la période de test (CO₂ moyen sur le test : 23,6 g/kWh) :

| Modèle | MAE (g/kWh) |
|---|---|
| Gradient boosting **avec** météo | **5,53** |
| Gradient boosting sans météo | 5,99 |
| Référence : même heure la veille | 6,46 |
| Référence : persistance (dernière valeur) | 8,96 |

MAE par horizon :

| h | GB avec météo | GB sans météo | Persistance | Veille |
|---|---|---|---|---|
| 1 | 3,37 | 3,09 | **2,20** | 6,41 |
| 6 | **5,44** | 5,94 | 9,50 | 6,49 |
| 12 | **5,98** | 6,57 | 10,58 | 6,50 |
| 24 | **5,60** | 6,27 | 6,51 | 6,51 |

Lecture : à 1 h, rien ne bat la persistance (le CO₂ varie peu en une heure). Au-delà de 3 h, le modèle bat les deux références, et la météo fait gagner environ 10 % d'erreur. L'erreur typique par horizon est affichée dans l'application comme une bande d'incertitude, et l'agent la reçoit.

## Notion 2 — Tool use (IA générative)

L'agent (boucle du TP7) dispose de trois outils :

| Outil | Ce qu'il fait |
|---|---|
| `prevision_co2(heures)` | la prévision heure par heure, avec l'erreur typique |
| `meilleur_creneau(duree_heures, avant_heure?)` | fenêtre de N heures consécutives au CO₂ moyen minimal, comparée à « maintenant » |
| `meteo_france(heures)` | vent, soleil, température prévus, pour **expliquer** le créneau |

Choix de conception : **le calcul du minimum est fait en Python**, pas par le LLM. Le LLM traduit la question (« lave-vaisselle de 3 h, fini avant 18 h » → `duree_heures=3, avant_heure="18:00"`), appelle les outils et rédige l'explication.

### Expérience : outil de calcul ou LLM seul ?

`evaluation_agent.py` : 10 questions annotées à la main (8 sur la consommation, 2 hors sujet), deux configurations :
- **A** : tous les outils ;
- **B** : sans `meilleur_creneau` ; le LLM doit trouver lui-même le minimum dans les 24 valeurs.

Mesures : bons outils et bons arguments (ou refus pour les hors-sujet), et bon créneau (l'heure de début optimale, calculée en Python, apparaît-elle dans la réponse ?).

Résultats (1er décembre 2026, `deepseek-flash`, température 0) :

| Configuration | bons outils / refus | bon créneau |
|---|---|---|
| A : avec `meilleur_creneau` | 10/10 | 8/8 |
| B : le LLM cherche seul | 10/10 | 7/8 |

Lecture :
- Les deux configurations choisissent toujours les bons outils et refusent les 2 questions hors sujet sans appeler d'outil.
- L'erreur de B (« machine à laver ») : le LLM propose 2h-4h au lieu de 3h-5h. Il a lu les 24 valeurs et « estimé » le minimum au lieu de le calculer. L'écart de CO₂ est minime (≈ 38 g/kWh dans les deux cas, bien en dessous de l'erreur du modèle), mais c'est le type d'erreur attendu : **un LLM prédit du texte, il ne calcule pas**. En A, le calcul est fait en Python et ne peut pas se tromper.
- Limites de l'expérience : 8 questions seulement (une erreur = 12 points), une seule exécution, et une vérification grossière (recherche de l'heure de début dans le texte).

## Limites

- **Météo d'apprentissage ≠ météo d'utilisation** : le modèle apprend sur la météo *observée* (réanalyse ERA5) mais reçoit des *prévisions* en production. Son erreur réelle est donc un peu plus forte que la MAE mesurée.
- **Le CO₂ français est déjà bas** (≈ 20-50 g/kWh, grâce au nucléaire et à l'hydraulique) : les écarts entre créneaux sont de quelques g/kWh, du même ordre que l'erreur du modèle. Le gain réel d'un décalage est modeste.
- Le taux éCO2mix ne tient compte que de la production **en France** (pas des importations).
- Le calendrier ne contient pas les jours fériés.
- La vérification du « bon créneau » par recherche de l'heure dans le texte est grossière.
