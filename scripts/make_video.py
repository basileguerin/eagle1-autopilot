"""Génère la vidéo livrable (20 à 30 s) : plusieurs atterrissages réussis enchaînés.

Lancement (depuis la racine du projet) :
    python -m scripts.make_video

Méthode :
1. Sélection : on joue les graines 0, 1, 2… SANS rendu (rapide) et on retient les
   atterrissages réussis (récompense ≥ 200) jusqu'à totaliser 20 à 30 s de vol.
2. Enregistrement : chaque épisode retenu est rejoué avec gymnasium.wrappers.RecordVideo,
   qui écrit UN fichier par épisode (≈ 400 images en mémoire au maximum, pas 1 250).
3. Assemblage : moviepy concatène les fichiers en lisant les images au fil de l'eau.

L'agent étant déterministe, rejouer une graine redonne exactement le même épisode.
"""
import tempfile
from pathlib import Path

import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from moviepy import VideoFileClip, concatenate_videoclips

from api.agent import ENV_ID, LanderAgent

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.zip"
OUTPUT = ROOT / "videos" / "eagle1_atterrissages.mp4"

FPS = 50                   # vitesse réelle de LunarLander
MIN_SECONDS, MAX_SECONDS = 20, 30
SUCCESS_THRESHOLD = 200


def play(agent: LanderAgent, env: gym.Env, seed: int) -> tuple[float, int]:
    """Joue un épisode complet ; renvoie (récompense totale, nombre de pas)."""
    obs, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    while not done:
        action, _ = agent.decide(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += reward
        steps += 1
        done = terminated or truncated
    return total, steps


def select_episodes(agent: LanderAgent) -> list[tuple[int, float, int]]:
    """Retient des atterrissages réussis jusqu'à totaliser 20 à 30 s de vidéo."""
    env = gym.make(ENV_ID)  # pas de rendu : sélection rapide
    selected, seconds, seed = [], 0.0, 0
    while seconds < MIN_SECONDS:
        reward, steps = play(agent, env, seed)
        duration = steps / FPS
        if reward >= SUCCESS_THRESHOLD and seconds + duration <= MAX_SECONDS:
            selected.append((seed, reward, steps))
            seconds += duration
        seed += 1
    env.close()
    return selected


def record(agent: LanderAgent, seeds: list[int], folder: Path) -> list[Path]:
    """Enregistre chaque épisode dans son propre fichier mp4 avec RecordVideo."""
    files = []
    for seed in seeds:
        env = RecordVideo(gym.make(ENV_ID, render_mode="rgb_array"), video_folder=str(folder),
                          name_prefix=f"seed-{seed}", episode_trigger=lambda _: True,
                          fps=FPS, disable_logger=True)
        play(agent, env, seed)
        env.close()  # la fermeture déclenche l'écriture du fichier de l'épisode
        files.append(folder / f"seed-{seed}-episode-0.mp4")
    return files


def main() -> None:
    agent = LanderAgent(MODEL_PATH)

    selected = select_episodes(agent)
    for seed, reward, steps in selected:
        print(f"graine {seed:3d} : récompense {reward:6.1f}, {steps} pas ({steps / FPS:.1f} s)")

    with tempfile.TemporaryDirectory() as tmp:
        files = record(agent, [seed for seed, _, _ in selected], Path(tmp))
        clips = [VideoFileClip(str(f)) for f in files]
        video = concatenate_videoclips(clips)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        video.write_videofile(str(OUTPUT), fps=FPS, codec="libx264", audio=False, logger=None)
        duration = video.duration
        for clip in clips:
            clip.close()

    print(f"Vidéo : {OUTPUT.relative_to(ROOT)} ({duration:.1f} s, {len(selected)} atterrissages)")


if __name__ == "__main__":
    main()
