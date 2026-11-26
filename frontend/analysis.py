"""Découpage des pas enregistrés en « circonstances » de vol (pour le tableau de bord).

Seuils physiques plutôt que quantiles : chaque tranche correspond à une phase du vol
lisible par un ingénieur, même si les tranches n'ont pas le même nombre de pas.
Rappel : un angle positif = module penché vers la gauche (rotation anti-horaire).
"""
import numpy as np
import pandas as pd

from charts import ACTION_NAMES

# Pour chaque circonstance : (colonne créée, titre, ordre d'affichage des tranches)
CIRCUMSTANCES = {
    "altitude": ("Selon l'altitude", ["haute (y > 1)", "descente (0,3 < y ≤ 1)",
                                      "approche (y ≤ 0,3)", "au sol (jambe posée)"]),
    "position": ("Selon la position horizontale", ["à gauche des poteaux", "entre les poteaux",
                                                   "à droite des poteaux"]),
    "inclinaison": ("Selon l'inclinaison", ["penché à gauche (> 5°)", "droit (± 5°)",
                                            "penché à droite (< −5°)"]),
    "vitesse": ("Selon la vitesse verticale", ["chute rapide (vy < −0,5)", "descente contrôlée",
                                               "stable ou montée (vy ≥ −0,05)"]),
}


def add_circumstances(steps: pd.DataFrame) -> pd.DataFrame:
    """Ajoute à chaque pas sa tranche d'altitude, de position, d'inclinaison et de vitesse."""
    df = steps.copy()
    on_ground = (df["left_leg"] > 0) | (df["right_leg"] > 0)
    angle_deg = np.degrees(df["angle"])

    # np.select : la première condition vraie l'emporte (comme une suite de if / elif / else).
    high, descent, approach, ground = CIRCUMSTANCES["altitude"][1]
    df["altitude"] = np.select([on_ground, df["y"] > 1, df["y"] > 0.3], [ground, high, descent],
                               default=approach)

    left, pad, right = CIRCUMSTANCES["position"][1]
    df["position"] = np.select([df["x"] < -0.2, df["x"] > 0.2], [left, right], default=pad)

    tilt_left, upright, tilt_right = CIRCUMSTANCES["inclinaison"][1]
    df["inclinaison"] = np.select([angle_deg > 5, angle_deg < -5], [tilt_left, tilt_right], default=upright)

    fast, controlled, stable = CIRCUMSTANCES["vitesse"][1]
    df["vitesse"] = np.select([df["vy"] < -0.5, df["vy"] >= -0.05], [fast, stable], default=controlled)
    df["action_name"] = df["action"].map(dict(enumerate(ACTION_NAMES)))
    return df


def action_shares(steps: pd.DataFrame, circumstance: str) -> pd.DataFrame:
    """Part de chaque action dans chaque tranche d'une circonstance (en %)."""
    counts = steps.groupby([circumstance, "action_name"]).size().rename("pas").reset_index()
    counts["total"] = counts.groupby(circumstance)["pas"].transform("sum")
    counts["part"] = counts["pas"] / counts["total"]
    return counts.rename(columns={circumstance: "tranche"})
