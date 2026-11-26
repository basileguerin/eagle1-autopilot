"""Génère la vidéo livrable (20 à 30 s) : plusieurs atterrissages réussis enchaînés.

Lancement (depuis la racine du projet) :
    python -m scripts.make_video

Méthode :
1. Sélection : on joue les graines 0, 1, 2… SANS rendu (rapide) et on retient les
   atterrissages réussis (récompense ≥ 200) jusqu'à totaliser 20 à 30 s de vol.
2. Enregistrement : chaque épisode retenu est rejoué avec gymnasium.wrappers.RecordVideo,
   qui écrit UN fichier par épisode (≈ 400 images en mémoire au maximum, pas 1 250).
3. Assemblage : moviepy concatène les fichiers en lisant les images au fil de l'eau.

La récompense cumulée est incrustée sur chaque image (wrapper RewardOverlay, placé sous
RecordVideo), et l'image finale de chaque atterrissage reste affichée 1 s pour lire le score.

L'agent étant déterministe, rejouer une graine redonne exactement le même épisode.
"""
import tempfile
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.wrappers import RecordVideo
from matplotlib import font_manager
from moviepy import ImageClip, VideoFileClip, concatenate_videoclips
from PIL import Image, ImageDraw, ImageFont

from api.agent import ENV_ID, LanderAgent

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best_model.zip"
OUTPUT = ROOT / "videos" / "eagle1_atterrissages.mp4"

FPS = 50                   # vitesse réelle de LunarLander
MIN_SECONDS, MAX_SECONDS = 24, 30  # critère : 20 à 30 s ; on vise ~25 s pour garder de la marge
SUCCESS_THRESHOLD = 200
HOLD_SECONDS = 1.0         # durée d'affichage de la dernière image de chaque atterrissage
# Police DejaVu Sans fournie avec matplotlib (la police par défaut de Pillow n'a pas les accents).
FONT = ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                            weight="bold")), 20)


class RewardOverlay(gym.Wrapper):
    """Incruste la récompense cumulée sur chaque image rendue.

    Placé SOUS RecordVideo : RecordVideo appelle render() sur ce wrapper,
    donc chaque image enregistrée porte déjà le score.
    """

    def reset(self, **kwargs):
        self.total, self.landed = 0.0, False
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total += reward
        self.landed = terminated and reward == 100  # +100 = module posé et immobile
        return obs, reward, terminated, truncated, info

    def render(self):
        image = Image.fromarray(self.env.render())
        draw = ImageDraw.Draw(image)
        draw.text((14, 10), f"Récompense : {self.total:6.1f}", font=FONT, fill="white")
        if self.landed:
            draw.text((image.width // 2, 70), "Atterrissage réussi", font=FONT, fill="#7CFC9A", anchor="mm")
        return np.asarray(image)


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
        duration = steps / FPS + HOLD_SECONDS
        if reward >= SUCCESS_THRESHOLD and seconds + duration <= MAX_SECONDS:
            selected.append((seed, reward, steps))
            seconds += duration
        seed += 1
    env.close()
    return selected


def record(agent: LanderAgent, seeds: list[int], folder: Path) -> list[tuple[Path, np.ndarray]]:
    """Enregistre chaque épisode dans son propre fichier mp4 avec RecordVideo.

    Renvoie aussi l'image finale (score final + « Atterrissage réussi ») : à l'écriture,
    RecordVideo peut perdre la toute dernière image à cause d'un arrondi sur le temps.
    """
    episodes = []
    for seed in seeds:
        env = RecordVideo(RewardOverlay(gym.make(ENV_ID, render_mode="rgb_array")), video_folder=str(folder),
                          name_prefix=f"seed-{seed}", episode_trigger=lambda _: True,
                          fps=FPS, disable_logger=True)
        play(agent, env, seed)
        final_frame = env.render()  # image finale, gardée pour la pause de fin d'épisode
        env.close()  # la fermeture déclenche l'écriture du fichier de l'épisode
        episodes.append((folder / f"seed-{seed}-episode-0.mp4", final_frame))
    return episodes


def main() -> None:
    agent = LanderAgent(MODEL_PATH)

    selected = select_episodes(agent)
    for seed, reward, steps in selected:
        print(f"graine {seed:3d} : récompense {reward:6.1f}, {steps} pas ({steps / FPS:.1f} s)")

    with tempfile.TemporaryDirectory() as tmp:
        clips = []
        for path, final_frame in record(agent, [seed for seed, _, _ in selected], Path(tmp)):
            # L'épisode, puis son image finale figée HOLD_SECONDS pour lire le score.
            clips += [VideoFileClip(str(path)), ImageClip(final_frame).with_duration(HOLD_SECONDS)]
        video = concatenate_videoclips(clips)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        video.write_videofile(str(OUTPUT), fps=FPS, codec="libx264", audio=False, logger=None)
        duration = video.duration
        for clip in clips:
            clip.close()

    print(f"Vidéo : {OUTPUT.relative_to(ROOT)} ({duration:.1f} s, {len(selected)} atterrissages)")


if __name__ == "__main__":
    main()
