"""Mini interface : on pose sa question, l'agent répond.  Lancement : streamlit run chat.py"""
import streamlit as st

st.set_page_config(page_title="Quand consommer ?", page_icon="🔌")
st.title("🔌 Quand consommer mon électricité ?")
st.caption("L'assistant prévoit le CO₂ de l'électricité française et consulte la météo pour vous répondre.")

try:
    import agent
except KeyError:
    st.error("Fichier .env manquant : copiez .env.example en .env et mettez votre clé.")
    st.stop()

if "historique" not in st.session_state:
    st.session_state.historique = []  # liste de (question, réponse, appels d'outils)

for question, reponse, trace in st.session_state.historique:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        for t in trace:
            with st.expander(f"🔧 {t['outil']}({t['arguments']})"):
                st.json(t["resultat"])
        st.write(reponse)

question = st.chat_input("Ex. : Quand lancer ma machine à laver ?")
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        with st.spinner("Je consulte la prévision et la météo…"):
            try:
                reponse, trace = agent.assistant(question)
            except Exception as e:  # LLM injoignable (pas d'internet), clé invalide…
                st.error(f"L'assistant n'a pas pu joindre le LLM : {e}")
                st.stop()
        for t in trace:
            with st.expander(f"🔧 {t['outil']}({t['arguments']})"):
                st.json(t["resultat"])
        st.write(reponse)
    st.session_state.historique.append((question, reponse, trace))
