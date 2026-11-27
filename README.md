# Eagle-1 – Pilote automatique par apprentissage par renforcement

Agent **DQN** (Stable-Baselines3) qui pose le module lunaire Eagle-1 **précisément, en douceur et avec un minimum de carburant** dans l'environnement `LunarLander-v3` (Gymnasium). Il est servi par une **API FastAPI** et piloté depuis une **interface Streamlit** (GUI + tableau de bord).

<p align="center"><img src="assets/atterrissage.gif" alt="Atterrissage réussi de l'agent" width="360"></p>

## Résultats

| Agent | Récompense moyenne |
|---|---|
| Aléatoire | ≈ −190 ± 125 |
| DQN, réglages par défaut (100 000 pas) | entre −84 et +25 selon les exécutions |
| **DQN optimisé (500 000 pas)** | **232,9 ± 58,3** sur 100 épisodes – 86 % ≥ 200 |

Objectif de la mission : **≥ 200 de moyenne sur 100 épisodes** ✅

Une vidéo de 26 s (3 atterrissages consécutifs, récompense affichée à l'écran) est disponible dans [`videos/eagle1_atterrissages.mp4`](videos/eagle1_atterrissages.mp4).

## Démarche

1. **Exploration et baseline** : l'espace d'action est discret (4 actions), d'où le choix de DQN.
2. **Optimisation des hyperparamètres**, un à la fois. Configuration retenue : `gradient_steps=4`, `learning_rate=3e-4`, `batch_size=128`, `gamma=0.995`.
3. **Déploiement** : une API, une GUI et un tableau de bord, plus l'analyse des décisions de l'agent.

Tout est détaillé dans le notebook [`notebooks/P11_pilote_automatique_eagle1.ipynb`](notebooks/P11_pilote_automatique_eagle1.ipynb).

## Ce que l'agent a appris

- **Freinage tardif** : il se laisse tomber, puis freine près du sol. Cette stratégie économise le carburant, et personne ne l'a programmée.
- **Propulseurs latéraux pour se redresser**, et non pour se déplacer. Pour aller sur le côté, il s'incline puis pousse avec le moteur principal.
- **Point faible** : environ 10 % des parties échouent, le plus souvent parce que l'agent plane sans se poser. Sur les seuls atterrissages, l'écart-type tombe à ≈ 28.

## Architecture

```
frontend/ (Streamlit)  ── HTTP ──►  api/ (FastAPI)  ──►  models/best_model.zip
Partie, Tableau de bord                             ──►  data/*.csv, videos/
```

Toute la logique RL (modèle, simulation, décisions) est **côté API**. L'interface n'importe ni Stable-Baselines3 ni Gymnasium.

| Endpoint | Rôle |
|---|---|
| `POST /play` | reçoit un état (8 valeurs), renvoie l'action et les Q-valeurs |
| `POST /episode` | joue une partie complète, l'enregistre, renvoie sa trajectoire |
| `GET /episodes`, `GET /steps` | historique des parties pour le tableau de bord |
| `GET /episodes/{id}/video` | vidéo d'une partie |

## Installation et lancement

Le projet a été testé avec Python 3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Si l'installation de Box2D échoue : `sudo apt install swig build-essential python3-dev`.

Depuis la racine du projet, dans deux terminaux :

```bash
uvicorn api.main:app            # API : http://127.0.0.1:8000/docs
streamlit run frontend/app.py   # interface : http://localhost:8501
```

Pour régénérer la vidéo : `python -m scripts.make_video`.

## Structure du dépôt

```
api/          API FastAPI : modèle, endpoints, historique CSV
frontend/     interface Streamlit : page Partie (GUI) et page Tableau de bord
scripts/      génération de la vidéo (RecordVideo)
models/       modèle final utilisé par l'API
notebooks/    notebook du projet (exploration, optimisation, déploiement)
              + data/ : copie figée des 100 parties analysées en section 3.4
data/         historique des parties jouées par l'API (créé au lancement, non versionné)
videos/       vidéo livrable
exercices/    exercices préparatoires (CartPole, FrozenLake, DQN)
```

---

Projet réalisé par Basile Guerin dans le cadre du parcours AI Engineer d'OpenClassrooms (projet 11, mission fictive « AstroDynamics »).
