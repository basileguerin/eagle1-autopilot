"""Tableau de bord : suivi des performances de l'agent sur l'ensemble des parties.

Les données viennent de l'API (GET /episodes et GET /steps) ; les parties sont jouées
par l'API (POST /episode). Cette page ne fait que lancer, agréger et afficher.
"""
import pandas as pd
import requests
import streamlit as st

import analysis
import api_client
import charts

st.set_page_config(page_title="Eagle-1 – Tableau de bord", page_icon="📊", layout="wide")
st.title("Tableau de bord du pilote automatique")


@st.cache_data(ttl=60, show_spinner="Chargement de l'historique…")
def load_history() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historique des parties et des pas (mis en cache pour ne pas rappeler l'API à chaque clic)."""
    return pd.DataFrame(api_client.get_episodes()), pd.DataFrame(api_client.get_steps())


# --- Alimenter l'historique ---
with st.sidebar:
    st.header("Lancer des parties")
    n_runs = int(st.number_input("Nombre de parties", min_value=1, max_value=500, value=100, step=10))
    st.caption("Parties jouées par l'API, sans vidéo, avec une graine aléatoire.")
    if st.button("Lancer", type="primary", width="stretch"):
        progress = st.progress(0.0)
        try:
            for i in range(n_runs):
                api_client.play_episode(record_video=False)
                progress.progress((i + 1) / n_runs, text=f"Partie {i + 1} / {n_runs}")
        except requests.RequestException as exc:
            st.error(f"Échec de l'appel à l'API : {exc}")
        load_history.clear()  # l'historique a changé : on vide le cache

try:
    episodes, steps = load_history()
except requests.RequestException:
    st.error(f"API injoignable sur {api_client.API_URL}. Lancez-la avec : `uvicorn api.main:app`")
    st.stop()

if episodes.empty:
    st.info("Aucune partie enregistrée : utilisez **Lancer** dans la barre latérale.")
    st.stop()

episodes["numero"] = range(1, len(episodes) + 1)

# --- Filtre : parties analysées ---
scope = st.segmented_control("Parties analysées", ["100 dernières", "20 dernières", "Toutes"],
                             default="100 dernières")
if scope == "100 dernières":
    episodes = episodes.tail(100)
elif scope == "20 dernières":
    episodes = episodes.tail(20)
steps = steps[steps["episode_id"].isin(episodes["episode_id"])]

# --- Chiffres clés ---
rewards = episodes["total_reward"]
outcomes = episodes["outcome"].value_counts()
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Parties", len(episodes))
c2.metric("Récompense moyenne", f"{rewards.mean():.1f}", help="Objectif du brief : ≥ 200 sur 100 parties")
c3.metric("Écart-type", f"{rewards.std(ddof=0):.1f}", help="Plus il est faible, plus l'agent est régulier")
c4.metric("Réussite (≥ 200)", f"{episodes['success'].mean():.0%}")
c5.metric("Moteur principal", f"{episodes['main_engine_steps'].mean():.0f} pas/partie",
          help="Indicateur de consommation : −0,3 point par pas")

st.caption(" · ".join(f"{icon} {name} : {outcomes.get(name, 0)}" for name, icon in
                      [("atterrissage", "✅"), ("temps écoulé", "⏱️"), ("crash", "💥")]))

if len(episodes) >= 100:
    if rewards.mean() >= charts.SUCCESS_THRESHOLD:
        st.success(f"✅ Critère du brief atteint : {rewards.mean():.1f} ± {rewards.std(ddof=0):.1f} "
                   f"sur {len(episodes)} parties.")
    else:
        st.warning(f"⚠️ Critère du brief non atteint : {rewards.mean():.1f} < 200 sur {len(episodes)} parties.")
else:
    st.info(f"ℹ️ {len(episodes)} partie(s) analysée(s) : le critère du brief se juge sur 100 parties.")

# --- Performances ---
st.header("Performances")
left, right = st.columns([3, 2])
with left:
    st.altair_chart(charts.reward_per_episode(episodes), width="stretch")
with right:
    st.altair_chart(charts.reward_histogram(episodes), width="stretch")

# --- Décisions selon la circonstance ---
st.header("Décisions de l'agent selon la circonstance")
st.caption(f"Répartition des actions sur {len(steps):,} pas de vol".replace(",", " "))
st.html(charts.action_legend_html())
steps = analysis.add_circumstances(steps)
circumstances = list(analysis.CIRCUMSTANCES.items())
for row in range(0, len(circumstances), 2):  # 2 graphiques par ligne, lignes alignées
    for col, (column, (title, order)) in zip(st.columns(2), circumstances[row:row + 2]):
        with col:
            shares = analysis.action_shares(steps, column)
            st.altair_chart(charts.decisions_by(shares, title, order), width="stretch")

# --- Carburant ---
st.header("Carburant")
left, right = st.columns([3, 2])
with left:
    st.altair_chart(charts.fuel_vs_reward(episodes), width="stretch")

with st.expander("Historique des parties"):
    st.dataframe(episodes.iloc[::-1], width="stretch", hide_index=True)
