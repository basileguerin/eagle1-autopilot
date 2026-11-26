"""Client HTTP de l'API Eagle-1 : le SEUL point de contact entre le frontend et le modèle.

Le frontend n'importe ni Stable-Baselines3 ni Gymnasium : il ne connaît que les URL de l'API.
"""
import os

import requests

API_URL = os.getenv("EAGLE_API_URL", "http://127.0.0.1:8000")
TIMEOUT = 120  # secondes : une partie avec vidéo prend quelques secondes côté serveur


def _get(path: str, **params):
    response = requests.get(f"{API_URL}{path}", params=params or None, timeout=TIMEOUT)
    response.raise_for_status()
    return response


def health() -> dict:
    return requests.get(f"{API_URL}/health", timeout=5).json()


def play_episode(seed: int | None = None, record_video: bool = True) -> dict:
    """Demande à l'API de jouer une partie complète ; renvoie résumé + trajectoire."""
    response = requests.post(f"{API_URL}/episode", timeout=TIMEOUT,
                             json={"seed": seed, "record_video": record_video})
    response.raise_for_status()
    return response.json()


def get_video(episode_id: str) -> bytes:
    return _get(f"/episodes/{episode_id}/video").content


def get_episodes() -> list[dict]:
    return _get("/episodes").json()


def get_steps(episode_id: str | None = None) -> list[dict]:
    params = {"episode_id": episode_id} if episode_id else {}
    return _get("/steps", **params).json()
