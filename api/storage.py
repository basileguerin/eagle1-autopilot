"""Historique des parties au format CSV (lu ensuite par le tableau de bord via l'API).

Deux fichiers :
- episodes.csv : une ligne par partie (résumé) ;
- steps.csv    : une ligne par pas (état, action, récompense) → analyse des décisions.
"""
import csv
import os
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from api.agent import OBS_NAMES

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("EAGLE_DATA_DIR", ROOT / "data"))
EPISODES_CSV = DATA_DIR / "episodes.csv"
STEPS_CSV = DATA_DIR / "steps.csv"

EPISODE_FIELDS = [
    "episode_id", "timestamp", "seed", "total_reward", "length", "outcome",
    "success", "main_engine_steps", "side_engine_steps", "has_video",
]
STEP_FIELDS = ["episode_id", "step", *OBS_NAMES, "action", "reward"]

# FastAPI exécute les endpoints dans plusieurs threads : le verrou empêche deux
# parties simultanées d'écrire dans le même fichier en même temps (lignes mélangées).
_lock = threading.Lock()


def _append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    """Ajoute des lignes à un CSV, en écrivant l'en-tête si le fichier est nouveau."""
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def save_episode(summary: dict, steps: list[dict]) -> None:
    """Enregistre le résumé d'une partie et le détail de ses pas."""
    with _lock:
        _append_rows(STEPS_CSV, STEP_FIELDS, steps)
        _append_rows(EPISODES_CSV, EPISODE_FIELDS, [summary])


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    with _lock:
        df = pd.read_csv(path)
    return df.replace({np.nan: None})  # NaN n'est pas valide en JSON


def load_episodes() -> list[dict]:
    """Toutes les parties enregistrées, de la plus ancienne à la plus récente."""
    return _read_csv(EPISODES_CSV).to_dict(orient="records")


def load_steps(episode_id: str | None = None) -> list[dict]:
    """Les pas enregistrés, éventuellement filtrés sur une partie."""
    df = _read_csv(STEPS_CSV)
    if episode_id is not None and not df.empty:
        df = df[df["episode_id"] == episode_id]
    return df.to_dict(orient="records")
