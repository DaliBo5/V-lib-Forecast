# 🚲 Vélib' Forecast : prévoir la disponibilité des stations Vélib'

Prévision du **nombre de vélos disponibles dans chaque station Vélib' Métropole** dans 1 h, 3 h et 24 h,
à partir de données collectées en temps réel, de la météo et du calendrier.

**Pourquoi c'est utile** : les stations vides le matin dans les quartiers résidentiels et pleines dans
les quartiers de bureaux sont le premier problème des vélos en libre-service. Anticiper ces situations
permet à l'opérateur de **planifier la redistribution des vélos par camion** et aux usagers de choisir une autre station.

> ⚠️ Les chiffres et graphiques actuellement dans `reports/` proviennent de **données synthétiques**
> (mode démo) qui servent à tester le pipeline. Ils seront remplacés par les résultats sur les vraies
> données après 3 à 4 semaines de collecte.

---

## Architecture

```mermaid
flowchart LR
    A[API GBFS Vélib'<br/>toutes les 10 min] -->|GitHub Actions| B[(branche data<br/>instantanés CSV)]
    M[Open-Meteo] --> C
    K[Jours fériés,<br/>vacances scolaires] --> C
    B --> C[Série horaire<br/>par station]
    C --> D[Variables<br/>+ clustering KMeans]
    D --> E[LightGBM<br/>1 modèle / horizon]
    E --> F[FastAPI]
    E --> G[Dashboard Streamlit]
    E --> H[MLflow]
```

| Étape | Fichier | Rôle |
|---|---|---|
| Collecte | `collector/collect.py`, `.github/workflows/collect.yml` | instantané de ~1 400 stations toutes les 10 min, poussé sur la branche `data` |
| Préparation | `src/data/load.py` | instantanés → une ligne par station et par heure (heure de Paris), petits trous comblés |
| Météo | `src/data/weather.py` | température, pluie et vent horaires (Open-Meteo, gratuit) |
| Variables | `src/features/` | décalages temporels, profil habituel, calendrier, météo, groupe de station |
| Modèles | `src/models/train.py` | références simples + LightGBM, validation chronologique, MLflow |
| Service | `api/main.py`, `app/streamlit_app.py` | API REST et dashboard cartographique |

---

## Démarrage rapide

```bash
git clone https://github.com/<ton-compte>/velib-forecast.git && cd velib-forecast
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r requirements-dev.txt

make demo     # données synthétiques -> préparation -> entraînement (≈ 1 min)
make api      # http://localhost:8000/docs
make app      # http://localhost:8501
make test     # tests unitaires
```

Sans `make` (Windows) : regarde les commandes dans le `Makefile` et lance-les une par une.

### Passer aux vraies données

1. **Pousser le dépôt sur GitHub** : le workflow `collect-velib` démarre tout seul et collecte un
   instantané toutes les 10 minutes sur la branche `data`. Pour vérifier :
   onglet *Actions* → *collect-velib* → *Run workflow*.
2. **Attendre au moins 3 semaines** (le modèle utilise la valeur de la semaine précédente,
   il faut donc une semaine d'historique + du temps pour l'entraînement + une semaine de test).
3. Récupérer les données et entraîner :

```bash
git fetch origin data && git worktree add ../velib-data data
python -m src.data.load --raw-dir ../velib-data/data/raw
python -m src.data.weather --start 2026-11-12          # date du premier instantané
python -m src.models.train --run-name reel-v1
```

Alternative sans GitHub : `make collect` sur ta machine (elle doit rester allumée).

---

## Modélisation

**Cible** : nombre de vélos disponibles à *t + h* pour h ∈ {1, 3, 24} heures. Un modèle par horizon,
commun à toutes les stations.

**Variables** (toutes connues à l'instant *t*, pas de fuite d'information) :

| Famille | Variables |
|---|---|
| Situation actuelle | vélos à t, t-1, t-2, t-3, tendance, taux de remplissage, moyenne et écart-type sur 24 h |
| Saisonnalité | même heure la veille, même heure la semaine précédente, profil habituel de la station (heure × type de jour) |
| Calendrier | heure (encodage cyclique), jour, week-end, jour férié, vacances scolaires de Paris |
| Météo | température, pluie, vent à l'heure visée |
| Station | capacité, latitude, longitude, groupe (KMeans) |

**Groupes de stations** : chaque station est décrite par son taux de remplissage moyen sur 48 heures
(24 h de jour travaillé + 24 h de week-end), puis regroupée par KMeans. On retrouve des profils
« résidentiel », « bureaux », « loisirs » et « mixte ».

![Profils des stations](reports/profils_stations.png)

**Validation** : la dernière semaine sert de test ; on entraîne uniquement sur ce qui précède
(les 3 derniers jours d'entraînement servent à l'arrêt anticipé de LightGBM). Un découpage aléatoire
donnerait des scores trop optimistes, car des heures voisines se ressemblent beaucoup.

**Références** auxquelles le modèle est comparé : persistance (« rien ne change »), même heure la
veille, même heure la semaine précédente, profil moyen de la station.

---

## Résultats

*Démo sur données synthétiques (150 stations, 6 semaines) : à remplacer par les résultats réels.*

| Horizon | MAE modèle (vélos) | Meilleure référence | MAE référence | Gain |
|---|---|---|---|---|
| 1 h | 1,75 | persistance | 2,36 | −26 % |
| 3 h | 2,84 | profil | 3,63 | −22 % |
| 24 h | 3,48 | profil | 3,64 | −5 % |

![MAE par horizon](reports/mae_par_horizon.png)

**Ce qu'on observe**
- à 1 h, la situation actuelle domine : le modèle améliore surtout la persistance en anticipant les pics ;
- à 24 h, l'état actuel n'apporte presque plus rien et le modèle se rapproche du profil habituel ;
- la détection des stations vides a une bonne précision mais un rappel faible : un modèle de régression
  optimisé pour l'erreur moyenne prédit rarement « 0 ». Piste : un classifieur dédié (voir plus bas).

![Erreur selon l'heure](reports/mae_par_heure.png)

---

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | état du service, dernière donnée disponible |
| GET | `/stations` | liste des stations avec leur groupe |
| GET | `/predict?station_id=…&horizon=3` | prévision pour une station |
| GET | `/predict/all?horizon=1&only_risk=true` | stations qui risquent d'être vides ou pleines |
| POST | `/reload` | recharge les données après une nouvelle collecte |

```bash
curl "http://localhost:8000/predict?station_id=213688169&horizon=3"
```

## Dashboard

- **Carte** : stations colorées selon le remplissage prévu, liste des stations à surveiller ;
- **Une station** : historique de la semaine et prévisions à 1 h, 3 h et 24 h ;
- **Performance** : métriques, graphiques, comparaison prévu / réel sur la semaine de test.

## Déploiement

- `docker compose up --build` lance l'API (port 8000) et le dashboard (port 8501) ;
- démo en ligne gratuite : **Hugging Face Spaces** (SDK Streamlit) ou **Render** (Docker),
  en incluant `models/`, `data/processed/` et `reports/`.

---

## Limites et pistes d'amélioration

- **Météo** : entraînement avec la météo observée, prédiction avec la météo prévue (légèrement moins précise) ;
- **Données** : quelques semaines seulement, donc pas d'effet saisonnier (été/hiver) appris ;
- **Stations vides** : ajouter un classifieur `P(station vide dans h heures)` avec un seuil choisi
  selon le coût d'une fausse alerte pour l'opérateur ;
- **Vélos électriques** : prévoir séparément mécaniques et électriques (déjà collectés) ;
- **Voisinage** : utiliser l'état des stations proches (une station vide reporte la demande sur ses voisines) ;
- **Modèles** : tester un modèle global de séries temporelles (Temporal Fusion Transformer, N-HiTS) ;
- **MLOps** : réentraînement automatique hebdomadaire et suivi de la dérive des données (Evidently).

---

## Structure

```
velib-forecast/
├── .github/workflows/   collecte planifiée + tests
├── collector/           collecte GBFS
├── src/
│   ├── data/            préparation, météo, données synthétiques
│   ├── features/        calendrier, variables, clustering
│   ├── models/          entraînement et évaluation
│   └── predict.py       prédictions sur les dernières données
├── api/                 FastAPI
├── app/                 Streamlit
├── notebooks/           exploration des données
├── tests/               tests unitaires (pytest)
├── reports/             métriques et graphiques
├── Dockerfile, docker-compose.yml, Makefile
```

## Données et licences

- Vélib' Métropole, flux GBFS ouvert : [velib-metropole.fr](https://www.velib-metropole.fr/donnees-open-data-gbfs-du-service-velib-metropole), Licence Ouverte (Etalab) ;
- météo : [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) ;
- vacances scolaires : data.education.gouv.fr.

---

*Projet réalisé par Mohamed Ali Bouderbala, M2 Intelligence Artificielle et Machine Learning (PSTB).*
