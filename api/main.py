"""API FastAPI du pilote automatique Eagle-1.

Lancement (depuis la racine du projet) :
    uvicorn api.main:app --reload
Documentation interactive : http://127.0.0.1:8000/docs

Endpoints :
    GET  /health                    état de l'API et du modèle
    POST /play                      un état (8 valeurs) → une action (+ Q-valeurs)
    POST /episode                   joue une partie complète, l'enregistre, renvoie la trajectoire
    GET  /episodes                  historique des parties (pour le tableau de bord)
    GET  /episodes/{id}/video       vidéo mp4 d'une partie
    GET  /steps                     détail pas à pas (pour analyser les décisions)
"""
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from api import storage
from api.agent import ACTION_NAMES, ENV_ID, LanderAgent, episode_outcome

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("EAGLE_MODEL_PATH", ROOT / "models" / "best_model.zip"))
VIDEO_DIR = Path(os.getenv("EAGLE_VIDEO_DIR", ROOT / "videos" / "episodes"))
VIDEO_FPS = 50          # vitesse réelle de LunarLander (metadata["render_fps"])
SUCCESS_THRESHOLD = 200  # critère du brief

agent: LanderAgent | None = None
# Générateur de graines PROPRE à l'API : DQN.load() réinitialise le générateur global de
# NumPy avec la graine d'entraînement (42), ce qui rendrait les graines « aléatoires »
# identiques à chaque redémarrage du serveur.
seed_rng = np.random.default_rng()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle UNE fois au démarrage du serveur (et non à chaque requête)."""
    global agent
    agent = LanderAgent(MODEL_PATH)
    yield


app = FastAPI(title="Pilote automatique Eagle-1", version="1.0", lifespan=lifespan)


# --- Schémas des requêtes / réponses (validés automatiquement par Pydantic) ---

class Observation(BaseModel):
    observation: list[float] = Field(
        min_length=8, max_length=8,
        description="x, y, vx, vy, angle, vitesse angulaire, contact jambe gauche, contact jambe droite",
        examples=[[0.0, 1.4, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]],
    )


class Decision(BaseModel):
    action: int
    action_name: str
    q_values: list[float]


class EpisodeRequest(BaseModel):
    seed: int | None = Field(None, description="Graine de l'environnement (aléatoire si absente)")
    record_video: bool = True


class StepOut(BaseModel):
    step: int
    observation: list[float]
    action: int
    reward: float


class EpisodeSummary(BaseModel):
    episode_id: str
    timestamp: str
    seed: int
    total_reward: float
    length: int
    outcome: str
    success: bool
    main_engine_steps: int
    side_engine_steps: int
    has_video: bool


class EpisodeResult(EpisodeSummary):
    trajectory: list[StepOut]


# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_PATH.name, "env": ENV_ID}


@app.post("/play", response_model=Decision)
def play(obs: Observation):
    """Reçoit un état du module et renvoie l'action choisie par le pilote automatique."""
    action, q_values = agent.decide(obs.observation)
    return Decision(action=action, action_name=ACTION_NAMES[action], q_values=q_values)


@app.post("/episode", response_model=EpisodeResult)
def episode(req: EpisodeRequest):
    """Joue une partie complète côté serveur, l'enregistre en CSV et renvoie sa trajectoire.

    Les images sont écrites une par une dans le mp4 au fil de la partie (générateur),
    sans jamais garder tout l'épisode en mémoire (~288 Mo pour 400 images).
    """
    episode_id = uuid.uuid4().hex[:8]
    seed = req.seed if req.seed is not None else int(seed_rng.integers(0, 2**31 - 1))

    writer = None
    if req.record_video:
        VIDEO_DIR.mkdir(parents=True, exist_ok=True)
        # macro_block_size=8 : 600x400 est divisible par 8, pas de redimensionnement.
        writer = imageio.get_writer(VIDEO_DIR / f"{episode_id}.mp4", fps=VIDEO_FPS,
                                    macro_block_size=8, ffmpeg_log_level="error")

    trajectory = []
    try:
        for rec in agent.play_episode(seed=seed, render=req.record_video):
            if writer is not None:
                writer.append_data(rec.frame)  # l'image part sur le disque, puis est oubliée
            trajectory.append(rec)
    finally:
        if writer is not None:
            writer.close()

    last = trajectory[-1]
    actions = [r.action for r in trajectory]
    summary = EpisodeSummary(
        episode_id=episode_id,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        seed=seed,
        total_reward=round(sum(r.reward for r in trajectory), 2),
        length=len(trajectory),
        outcome=episode_outcome(last.reward, last.truncated),
        success=sum(r.reward for r in trajectory) >= SUCCESS_THRESHOLD,
        main_engine_steps=actions.count(2),
        side_engine_steps=actions.count(1) + actions.count(3),
        has_video=req.record_video,
    )

    steps_rows = [
        {"episode_id": episode_id, "step": r.step,
         **{name: round(v, 5) for name, v in zip(storage.OBS_NAMES, r.observation)},
         "action": r.action, "reward": round(r.reward, 5)}
        for r in trajectory
    ]
    storage.save_episode(summary.model_dump(), steps_rows)

    return EpisodeResult(
        **summary.model_dump(),
        trajectory=[StepOut(step=r.step, observation=r.observation, action=r.action,
                            reward=r.reward) for r in trajectory],
    )


@app.get("/episodes", response_model=list[EpisodeSummary])
def episodes():
    return storage.load_episodes()


@app.get("/episodes/{episode_id}/video")
def episode_video(episode_id: str):
    path = VIDEO_DIR / f"{episode_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Vidéo introuvable pour cette partie")
    return FileResponse(path, media_type="video/mp4")


@app.get("/steps")
def steps(episode_id: str | None = None):
    return storage.load_steps(episode_id)
