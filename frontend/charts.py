"""Graphiques Altair du tableau de bord."""
import altair as alt
import pandas as pd

# Noms et couleurs des actions de LunarLander (affichage uniquement).
# Les 3 actions motrices prennent les 3 premiers emplacements de la palette catégorielle
# (distinguables y compris pour les daltoniens) ; « rien » reste en gris neutre.
ACTION_NAMES = ["rien", "propulseur gauche", "moteur principal", "propulseur droit"]
ACTION_COLORS = ["#9c9c9c", "#257de0", "#f47230", "#00b894"]
ACTION_SCALE = alt.Scale(domain=ACTION_NAMES, range=ACTION_COLORS)

LINE_COLOR = "#257de0"
ANNOTATION_COLOR = "#666666"

HEIGHT = 260


# --- Tableau de bord ---------------------------------------------------------------------

# Issue d'une partie = un statut : palette de statut + forme (la couleur ne porte jamais seule le sens).
OUTCOMES = ["atterrissage", "temps écoulé", "crash"]
OUTCOME_SCALE = alt.Scale(domain=OUTCOMES, range=["#0aac23", "#fbb315", "#dc3c3d"])
OUTCOME_SHAPES = alt.Scale(domain=OUTCOMES, range=["circle", "square", "triangle-down"])
SUCCESS_THRESHOLD = 200

_EPISODE_TOOLTIP = [
    alt.Tooltip("numero:Q", title="partie n°"), alt.Tooltip("total_reward:Q", title="récompense", format=".1f"),
    alt.Tooltip("outcome:N", title="issue"), alt.Tooltip("length:Q", title="pas"),
    alt.Tooltip("main_engine_steps:Q", title="moteur principal (pas)"), alt.Tooltip("seed:Q", title="graine"),
]


def _threshold_rule(axis: str = "y") -> alt.Chart:
    data = pd.DataFrame({"v": [SUCCESS_THRESHOLD], "t": ["objectif 200"]})
    base = alt.Chart(data)
    rule = base.mark_rule(color=ANNOTATION_COLOR, strokeDash=[4, 4]).encode(**{axis: "v:Q"})
    if axis == "y":
        label = base.mark_text(align="left", dx=4, dy=-7, color=ANNOTATION_COLOR).encode(
            y="v:Q", x=alt.value(0), text="t:N")
    else:
        label = base.mark_text(align="left", dx=4, color=ANNOTATION_COLOR).encode(
            x="v:Q", y=alt.value(10), text="t:N")
    return rule + label


def reward_per_episode(episodes: pd.DataFrame, window: int = 20) -> alt.Chart:
    """Récompense de chaque partie + moyenne glissante + ligne d'objectif."""
    df = episodes.assign(moyenne=episodes["total_reward"].rolling(window, min_periods=1).mean())
    base = alt.Chart(df).encode(x=alt.X("numero:Q", title="partie n°"))
    points = base.mark_point(size=60, filled=True, opacity=0.8).encode(
        y=alt.Y("total_reward:Q", title="récompense"),
        color=alt.Color("outcome:N", scale=OUTCOME_SCALE, title="issue"),
        shape=alt.Shape("outcome:N", scale=OUTCOME_SHAPES, title="issue"),
        tooltip=_EPISODE_TOOLTIP,
    )
    rolling = base.mark_line(strokeWidth=2, color=LINE_COLOR).encode(
        y="moyenne:Q", tooltip=[alt.Tooltip("numero:Q", title="partie n°"),
                                alt.Tooltip("moyenne:Q", title=f"moyenne sur {window}", format=".1f")])
    last = df.iloc[[-1]].assign(t=f"moyenne glissante ({window})")
    rolling_label = alt.Chart(last).mark_text(align="right", dy=-10, color=LINE_COLOR).encode(
        x="numero:Q", y="moyenne:Q", text="t:N")
    return alt.layer(_threshold_rule(), rolling, points, rolling_label).properties(
        title="Récompense par partie", height=HEIGHT + 40)


def reward_histogram(episodes: pd.DataFrame) -> alt.Chart:
    """Distribution des récompenses : une cloche serrée au-dessus de 200 = agent fiable."""
    bars = alt.Chart(episodes).mark_bar(color=LINE_COLOR, cornerRadiusTopLeft=2,
                                        cornerRadiusTopRight=2).encode(
        x=alt.X("total_reward:Q", bin=alt.Bin(step=20), title="récompense (tranches de 20)"),
        y=alt.Y("count():Q", title="parties"),
        tooltip=[alt.Tooltip("total_reward:Q", bin=alt.Bin(step=20), title="tranche"),
                 alt.Tooltip("count():Q", title="parties")],
    )
    return alt.layer(bars, _threshold_rule("x")).properties(title="Distribution des récompenses",
                                                            height=HEIGHT + 40)


def action_legend_html() -> str:
    """Légende commune aux graphiques de décisions (affichée une seule fois, au-dessus).

    Une légende Vega placée sous chaque graphique dépasse de la hauteur que Streamlit
    réserve au graphique : elle était coupée. Une légende HTML unique évite le problème.
    """
    items = "".join(
        f'<span style="margin-right:1.2em;white-space:nowrap">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;'
        f'background:{color};margin-right:6px;vertical-align:-1px"></span>{name}</span>'
        for name, color in zip(ACTION_NAMES, ACTION_COLORS))
    return f'<div style="font-size:0.9rem">{items}</div>'


def decisions_by(shares: pd.DataFrame, title: str, order: list[str]) -> alt.Chart:
    """Barres empilées à 100 % : répartition des actions dans chaque tranche."""
    return alt.Chart(shares).mark_bar(stroke="white", strokeWidth=1).encode(
        y=alt.Y("tranche:N", title=None, sort=order, axis=alt.Axis(labelLimit=220)),
        x=alt.X("part:Q", title="part des pas", axis=alt.Axis(format="%"), stack="normalize"),
        color=alt.Color("action_name:N", scale=ACTION_SCALE, legend=None),
        order=alt.Order("action_order:Q"),
        tooltip=[alt.Tooltip("tranche:N"), alt.Tooltip("action_name:N", title="action"),
                 alt.Tooltip("part:Q", title="part", format=".0%"), alt.Tooltip("pas:Q", title="pas"),
                 alt.Tooltip("total:Q", title="pas dans la tranche")],
    ).transform_calculate(
        action_order=f"indexof({ACTION_NAMES}, datum.action_name)"
    # Streamlit fait tenir TOUT le graphique (titre + axes + barres) dans cette hauteur :
    # on réserve ~110 px aux titres et axes, puis 45 px par tranche.
    ).properties(title=title, height=45 * len(order) + 110)


def fuel_vs_reward(episodes: pd.DataFrame) -> alt.Chart:
    """Les parties les plus gourmandes en carburant sont-elles les meilleures ?"""
    points = alt.Chart(episodes).mark_point(size=60, filled=True, opacity=0.8).encode(
        x=alt.X("main_engine_steps:Q", title="pas de moteur principal"),
        y=alt.Y("total_reward:Q", title="récompense"),
        color=alt.Color("outcome:N", scale=OUTCOME_SCALE, title="issue"),
        shape=alt.Shape("outcome:N", scale=OUTCOME_SHAPES, title="issue"),
        tooltip=_EPISODE_TOOLTIP,
    )
    return alt.layer(_threshold_rule(), points).properties(title="Carburant et récompense",
                                                           height=HEIGHT + 40)
