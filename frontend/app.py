"""Page d'accueil du frontend Streamlit (GUI + tableau de bord).

Lancement (depuis la racine du projet, l'API doit tourner) :
    streamlit run frontend/app.py
"""
import requests
import streamlit as st

import api_client

st.set_page_config(page_title="Eagle-1 – Pilote automatique", page_icon="🚀", layout="wide")

st.title("Pilote automatique Eagle-1")
st.markdown(
    "Agent **DQN** (Stable-Baselines3) entraîné sur `LunarLander-v3` pour poser le module "
    "**précisément**, **en douceur** et avec un **minimum de carburant**.\n\n"
    "- **Partie** : lancer une partie jouée par l'agent et l'analyser image par image.\n"
    "- **Tableau de bord** : suivre les performances de l'agent sur l'ensemble des parties."
)

st.subheader("État de l'API")
try:
    info = api_client.health()
    st.success(f"API joignable sur {api_client.API_URL} – modèle `{info['model']}`, environnement `{info['env']}`")
except requests.RequestException:
    st.error(f"API injoignable sur {api_client.API_URL}. Lancez-la avec : `uvicorn api.main:app`")
