"""Cerveau de l'API : chargement du modèle DQN et jeu d'épisodes dans LunarLander.

Ce module est le seul endroit du projet qui importe Stable-Baselines3 et Gymnasium.
"""
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN

ENV_ID = "LunarLander-v3"
MAX_STEPS = 1000  # durée maximale d'un épisode (au-delà : troncature)

ACTION_NAMES = ["rien", "propulseur gauche", "moteur principal", "propulseur droit"]
OBS_NAMES = ["x", "y", "vx", "vy", "angle", "angular_velocity", "left_leg", "right_leg"]


@dataclass
class StepRecord:
    """Un pas de jeu : l'état observé, la décision de l'agent et ce qu'elle a rapporté."""

    step: int
    observation: list[float]       # état AVANT l'action (ce que l'agent a vu)
    action: int
    reward: float
    terminated: bool                # fin « naturelle » : posé, crash ou sortie d'écran
    truncated: bool                 # fin par limite de temps (1 000 pas)
    frame: np.ndarray | None = None  # image APRÈS l'action (si rendu demandé)


def episode_outcome(last_reward: float, truncated: bool) -> str:
    """Traduit la fin d'un épisode en issue lisible.

    LunarLander fixe la récompense du dernier pas à +100 si le module est posé
    et immobile, et à -100 en cas de crash ou de sortie de l'écran.
    """
    if truncated:
        return "temps écoulé"  # l'agent a plané jusqu'à la limite de 1 000 pas
    if last_reward == 100:
        return "atterrissage"
    if last_reward == -100:
        return "crash"
    return "autre"


class LanderAgent:
    """Enveloppe du modèle DQN : chargé une seule fois, réutilisé par tous les endpoints."""

    def __init__(self, model_path: str | Path):
        # CPU : pour un MLP 64x64, le GPU n'apporte rien et allonge le démarrage.
        self.model = DQN.load(str(model_path), device="cpu")

    def decide(self, observation) -> tuple[int, list[float]]:
        """Renvoie l'action choisie et les 4 Q-valeurs du réseau pour un état donné.

        L'action est l'argmax des Q-valeurs : c'est exactement ce que fait
        model.predict(obs, deterministic=True), mais on garde aussi les valeurs
        pour pouvoir montrer « à quel point » l'agent préfère une action.
        """
        obs = np.asarray(observation, dtype=np.float32)
        obs_tensor, _ = self.model.policy.obs_to_tensor(obs)
        with torch.no_grad():  # on ne fait que prédire, pas d'entraînement
            q_values = self.model.q_net(obs_tensor)[0].numpy()
        return int(q_values.argmax()), q_values.tolist()

    def play_episode(self, seed: int, render: bool = False):
        """Générateur : joue un épisode complet et produit (yield) un StepRecord par pas.

        Grâce au générateur, l'appelant traite chaque pas (et chaque image) dès qu'il
        est produit : on n'a jamais les ~400 images de l'épisode en mémoire en même temps.
        """
        env = gym.make(ENV_ID, render_mode="rgb_array" if render else None)
        try:
            obs, _ = env.reset(seed=seed)
            for step in range(MAX_STEPS):
                action, _ = self.decide(obs)
                next_obs, reward, terminated, truncated, _ = env.step(action)
                yield StepRecord(
                    step=step,
                    observation=[float(v) for v in obs],
                    action=action,
                    reward=float(reward),
                    terminated=terminated,
                    truncated=truncated,
                    frame=env.render() if render else None,
                )
                if terminated or truncated:
                    break
                obs = next_obs
        finally:
            env.close()  # libère Box2D/pygame même si l'appelant s'arrête en cours de route
