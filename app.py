"""Application web : streamlit run app.py"""
import altair as alt
import pandas as pd
import streamlit as st

import outils

st.set_page_config(page_title="Le meilleur moment pour consommer", page_icon="🔌", layout="wide")
st.title("🔌 Le meilleur moment pour consommer")
st.caption("Intensité carbone de l'électricité française : prévision 24 h (modèle de gradient boosting) "
           "+ assistant qui appelle la prévision et la météo (tool use). "
           "Données : éCO2mix (RTE, ODRÉ, Licence Ouverte) et Open-Meteo (CC BY 4.0).")


try:  # outils garde les données 15 min en cache et passe en mode hors ligne si besoin
    prev, obs = outils.prevision_co2_tableau()
except RuntimeError as e:  # ni internet ni copie de secours : on explique au lieu de planter
    st.error(str(e))
    st.stop()

if outils.hors_ligne():
    st.warning(f"📴 Mode hors ligne : éCO2mix ou Open-Meteo ne répond pas. Prévision calculée avec les "
               f"dernières données enregistrées (dernière mesure : {obs.index[-1]:%d/%m %Hh}).")

onglet_prev, onglet_agent, onglet_exp = st.tabs(["📈 Prévision", "💬 Assistant", "🧪 Expériences"])

# ------------------------------------------------------------------ 1. IA prédictive
with onglet_prev:
    obs = obs.tail(48).reset_index()
    obs.columns = ["heure", "co2"]
    prev["bas"] = prev["co2_prevu"] - prev["erreur_typique"]
    prev["haut"] = prev["co2_prevu"] + prev["erreur_typique"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Dernière mesure", f"{obs['co2'].iloc[-1]:.0f} g/kWh", obs["heure"].iloc[-1].strftime("%d/%m %Hh"))
    i = prev["co2_prevu"].idxmin()
    c2.metric("Heure la plus propre (24 h)", prev["heure"].iloc[i].strftime("%d/%m %Hh"), f"{prev['co2_prevu'].iloc[i]:.0f} g/kWh")
    c3.metric("Heure la plus carbonée (24 h)", prev["heure"].iloc[prev["co2_prevu"].idxmax()].strftime("%d/%m %Hh"),
              f"{prev['co2_prevu'].max():.0f} g/kWh")

    base = alt.Chart(prev).encode(x=alt.X("heure:T", title=None))
    graphe = (
        alt.Chart(obs).mark_line(color="gray").encode(x="heure:T", y=alt.Y("co2:Q", title="g CO2 / kWh"))
        + base.mark_area(opacity=0.25).encode(y="bas:Q", y2="haut:Q")
        + base.mark_line(point=True).encode(y="co2_prevu:Q", tooltip=["heure:T", "co2_prevu", "erreur_typique"])
    )
    st.altair_chart(graphe, width="stretch")
    st.caption("Gris : mesures des 48 dernières heures. Bleu : prévision ; la bande = ± erreur typique "
               "(MAE mesurée sur la période de test pour cet horizon).")

# ------------------------------------------------------------------ 2. IA générative
with onglet_agent:
    try:
        import agent
    except KeyError:
        agent = None
        st.error("Configurez LLM_BASE_URL, LLM_API_KEY et LLM_MODEL dans un fichier .env (voir .env.example).")

    exemples = ["Quand lancer ma machine à laver ?", "Je dois lancer le lave-vaisselle (3 h) avant 18h, quand ?",
                "Pourquoi l'électricité sera-t-elle plus propre cette nuit ?",
                "Quand recharger ma voiture électrique (6 h) ?"]
    choix = st.pills("Exemples", exemples)
    question = st.chat_input("Posez votre question…") or choix
    if question and agent:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"), st.spinner("L'agent réfléchit et appelle ses outils…"):
            try:
                reponse, trace = agent.assistant(question)
            except Exception as e:  # LLM injoignable (pas d'internet), clé invalide…
                st.error(f"L'assistant n'a pas pu joindre le LLM : {e}")
                st.stop()
            for t in trace:  # on montre les appels d'outils : c'est ce qu'on veut observer
                with st.expander(f"🔧 {t['outil']}({t['arguments']})"):
                    st.json(t["resultat"])
            st.write(reponse)

# ------------------------------------------------------------------ 3. Expériences
with onglet_exp:
    st.subheader("IA prédictive : MAE sur la période de test (juin → novembre 2026)")
    try:
        st.dataframe(pd.read_csv("data/resultats_modele.csv", index_col=0))
        st.line_chart(pd.read_csv("data/mae_par_horizon.csv", index_col=0))
        st.caption("Axe horizontal : horizon de prévision (heures). Axe vertical : MAE (g/kWh).")
    except FileNotFoundError:
        st.info("Lancez `python entrainement.py`.")
    st.subheader("IA générative : évaluation de l'agent")
    try:
        st.dataframe(pd.read_csv("data/resultats_agent.csv", index_col=0))
    except FileNotFoundError:
        st.info("Lancez `python evaluation_agent.py`.")
