"""GUI : visualiser une partie jouée par l'agent.

Toute la partie est jouée par l'API (POST /episode) ; cette page ne fait qu'afficher
la vidéo qu'elle a enregistrée.
"""
import requests
import streamlit as st

import api_client

st.set_page_config(page_title="Eagle-1 – Partie", page_icon="🚀", layout="centered")
st.title("Partie jouée par le pilote automatique")

# --- Paramètres de la partie ---
with st.sidebar:
    st.header("Nouvelle partie")
    random_seed = st.checkbox("Graine aléatoire", value=True)
    seed = None if random_seed else int(st.number_input("Graine", min_value=0, value=42, step=1))
    st.caption("Même graine = même partie : l'agent est déterministe.")
    launch = st.button("Lancer une partie", type="primary", width="stretch")

if launch:
    try:
        with st.spinner("L'agent pilote le module…"):
            result = api_client.play_episode(seed=seed, record_video=True)
            video = api_client.get_video(result["episode_id"])
        # session_state : conserve la partie quand Streamlit ré-exécute le script (à chaque clic).
        st.session_state["episode"] = result
        st.session_state["video"] = video
    except requests.RequestException as exc:
        st.error(f"Échec de l'appel à l'API ({api_client.API_URL}) : {exc}")

if "episode" not in st.session_state:
    st.info("Cliquez sur **Lancer une partie** dans la barre latérale.")
    st.stop()

result = st.session_state["episode"]
st.video(st.session_state["video"], format="video/mp4")

OUTCOME_ICONS = {"atterrissage": "✅", "crash": "💥", "temps écoulé": "⏱️"}
st.caption(f"{OUTCOME_ICONS.get(result['outcome'], '')} {result['outcome']} · "
           f"récompense {result['total_reward']:.1f} · {result['length']} pas · graine {result['seed']}")
