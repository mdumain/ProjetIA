"""Projet conso : interface Streamlit des TP5 et TP7."""
from os import error
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st

from src import predict
from src.recommendation import find_best_slot, find_slot_with_weather
from src.weather import get_weather
from src.agent import run_agent, create_client, MODEL

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports" / "results"
TZ = "Europe/Paris"

st.set_page_config(page_title="Projet Conso", page_icon="🌱", layout="wide")


# Les prévisions sont mises en cache cinq minutes au maximum.
# La demi-heure sert de clé pour éviter un horizon déjà commencé.
@st.cache_data(ttl=300, show_spinner=False)
def carbon_forecast(half_hour):
    return predict.get_carbon_forecast()


@st.cache_data(ttl=300, show_spinner=False)
def weather_forecast(city, hour):
    return get_weather(city=city, hours=48)


def current_carbon():
    key = pd.Timestamp.now(tz="UTC").ceil("30min").isoformat()
    return carbon_forecast(key)


def current_weather(city):
    key = pd.Timestamp.now(tz="UTC").floor("1h").isoformat()
    return weather_forecast(city, key)


def local_date(value):
    return pd.Timestamp(value).tz_convert(TZ).strftime("%d/%m/%Y à %Hh%M (%Z)")


def show_forecast(df):
    st.caption("Prévision produite le " + local_date(df["generated_at"].iloc[0]))
    st.caption("Dernière observation utilisée : " + local_date(df["forecast_origin"].iloc[0]))
    if pd.to_datetime(df["date_heure"], utc=True).min() < pd.Timestamp.now(tz="UTC").ceil("30min"):
        st.info("Cet affichage correspond à un ancien instantané. Actualise les prévisions pour obtenir le nouvel horizon.")
    a, b, c = st.columns(3)
    a.metric("Minimum prévu", f'{df["co2_predit"].min():.2f} gCO₂/kWh')
    b.metric("Moyenne prévue", f'{df["co2_predit"].mean():.2f} gCO₂/kWh')
    c.metric("Maximum prévu", f'{df["co2_predit"].max():.2f} gCO₂/kWh')
    graph = df[["date_heure", "co2_predit"]].copy()
    # Libellés locaux avec décalage explicite : pas de confusion au changement d'heure.
    graph["date_heure"] = pd.to_datetime(graph["date_heure"], utc=True).dt.tz_convert(TZ).dt.strftime("%d/%m %H:%M %z")
    graph = graph.rename(columns={"date_heure": "Heure française", "co2_predit": "CO₂ prévu (g/kWh)"})
    graph["ordre"] = range(len(graph))
    chart = alt.Chart(graph).mark_line(point=True).encode(
        x=alt.X("Heure française:N", sort=alt.SortField(field="ordre", order="ascending"), axis=alt.Axis(labelAngle=-60)),
        y=alt.Y("CO₂ prévu (g/kWh):Q"),
        order="ordre:Q",
        tooltip=["Heure française:N", "CO₂ prévu (g/kWh):Q"]
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(graph.drop(columns="ordre"), hide_index=True)
    st.download_button("Télécharger les prévisions CSV", df.to_csv(index=False).encode("utf-8"), "carbon_forecast.csv", "text/csv")
    st.caption("Source : RTE éCO2mix. Prévisions statistiques SARIMA, pas des mesures futures certaines.")


def page_forecast():
    st.header("TP5 — Prévisions carbone")
    st.write("48 prévisions à 30 minutes pour les prochaines 24 heures.")
    if st.button("Actualiser les prévisions", key="refresh_carbon"):
        try:
            with st.spinner("Récupération des données RTE et prévision SARIMA…"):
                carbon_forecast.clear()
                st.session_state["forecast"] = current_carbon()
        except Exception as error:
            st.error(f"Prévisions indisponibles : {error}")
    if "forecast" in st.session_state:
        show_forecast(st.session_state["forecast"])
    else:
        st.info("Clique sur Actualiser les prévisions pour commencer.")


def show_recommendation(result, generated_at):
    best = result["meilleur_creneau"]
    st.subheader("Créneau recommandé")
    st.write("**Début :** " + local_date(best["debut"]))
    st.write("**Fin :** " + local_date(best["fin"]))
    st.caption("Prévisions carbone produites le " + local_date(generated_at))
    if pd.Timestamp(best["debut"]) < pd.Timestamp.now(tz="UTC"):
        st.warning("Ce créneau est déjà commencé ou passé. Relance le calcul.")
    a, b, c = st.columns(3)
    a.metric("Intensité moyenne", f'{best["co2_moyen"]:.2f} gCO₂/kWh')
    b.metric("Émissions estimées", f'{best["emissions_g"]:.2f} gCO₂')
    reference = result["premier_creneau"]["emissions_g"]
    saved = round(reference - best["emissions_g"], 2)
    reduction = saved / reference * 100 if reference > 0 else None
    c.metric("Réduction estimée", f"{reduction:.2f} %" if reduction is not None else "Non définie")
    if saved < 0:
        st.warning(f"Ce créneau émettrait environ {-saved:.2f} gCO₂ de plus que le premier créneau disponible.")
    else:
        st.write(f"Économie estimée par rapport au premier créneau disponible : {saved:.2f} gCO₂.")
    st.caption(f'Créneaux compatibles : {result.get("nombre_creneaux_compatibles", result["nombre_creneaux"])} / {result["nombre_creneaux"]}')
    if "meteo" in result:
        weather = result["meteo"]
        st.subheader("Séchage extérieur — " + weather["ville"])
        if weather["sechage_favorable"]:
            st.success("Conditions favorables selon nos critères de séchage.")
            st.write(local_date(weather["debut_sechage"]) + " → " + local_date(weather["fin_sechage"]))
        else:
            st.warning("Aucun créneau compatible. Le résultat est optimisé uniquement selon le carbone.")
        st.caption(weather.get("message", ""))
    with st.expander("Données calculées par Python"):
        st.json(result)
    st.caption("Hypothèses : puissance constante pendant le cycle, intensité moyenne du mix électrique. Les émissions évitées et le séchage ne sont pas garantis.")


def page_optimization():
    st.header("Optimisation de la consommation")
    with st.form("optimization"):
        duration = st.number_input("Durée du cycle (minutes)", min_value=1, max_value=1440, value=120, step=15)
        energy = st.number_input("Consommation totale (kWh)", min_value=0.01, value=0.8, step=0.1, format="%.2f")
        outdoor = st.checkbox("Prendre en compte le séchage extérieur")
        st.caption("La ville et la durée de séchage sont utilisées uniquement si la case est cochée.")
        city = st.text_input("Ville française", value="Belfort")
        drying = st.number_input("Durée du séchage (heures)", min_value=1, max_value=12, value=3)
        submit = st.form_submit_button("Calculer le meilleur créneau")
    if submit:
        st.session_state.pop("recommendation", None)
        try:
            with st.spinner("Calcul du meilleur créneau…"):
                df = current_carbon()
                if outdoor:
                    if not city.strip():
                        raise ValueError("Indique une ville française.")
                    result = find_slot_with_weather(df, current_weather(city.strip()), duration_minutes=int(duration), energy_kwh=float(energy), drying_hours=int(drying))
                else:
                    result = find_best_slot(df, duration_minutes=int(duration), energy_kwh=float(energy))
                st.session_state["recommendation"] = (result, df["generated_at"].iloc[0])
        except Exception as error:
            st.error(f"Calcul impossible : {error}")
    if "recommendation" in st.session_state:
        result, generated_at = st.session_state["recommendation"]
        st.caption("Résultat du dernier calcul validé avec le bouton.")
        show_recommendation(result, generated_at)


def render_chat_message(item):
    with st.chat_message(item["role"]):
        st.markdown(item["content"])
        if "details" in item:
            result = item["details"]
            st.caption(f'{result["modele"]} · {result["nombre_appels_llm"]} appel(s) LLM · {result["temps_secondes"]:.2f} s · statut : {result["statut"]}')
            calls = result["appels_outils"]
            with st.expander(f"Tool use : {len(calls)} appel(s)"):
                for call in calls:
                    st.write("**" + call["outil"] + "**")
                    st.write("Arguments :")
                    st.json(call["arguments"])
                    st.write("Résultat Python :")
                    st.json(call["resultat"])
                    st.caption(f'Cache : {call["cache"]} · {call["temps_secondes"]:.3f} s')
                if not calls:
                    st.write("Aucun outil demandé.")


def page_assistant():
    st.header("TP7 — Assistant IA")
    st.caption(f"Modèle local Ollama : {MODEL}. Les données externes nécessitent Internet.")
    st.session_state.setdefault("chat", [])
    st.session_state.setdefault("agent_history", [])
    if st.button("Réinitialiser la conversation"):
        st.session_state["chat"] = []
        st.session_state["agent_history"] = []
    for item in st.session_state["chat"]:
        render_chat_message(item)
    question = st.chat_input("Quand lancer ma machine de 2 h consommant 800 Wh ?")
    if question and question.strip():
        item = {"role": "user", "content": question}
        st.session_state["chat"].append(item)
        render_chat_message(item)
        try:
            with st.spinner("Qwen3 analyse la demande et exécute les outils nécessaires…"):
                result = run_agent(question, history=st.session_state["agent_history"], client=create_client())
            st.session_state["agent_history"] = result["historique"]
            item = {"role": "assistant", "content": result["reponse"], "details": result}
        except Exception:
            item = {"role": "assistant", "content": "Impossible de traiter cette demande. Vérifie que le serveur Ollama fonctionne et que le modèle est installé, puis réessaie."}
        st.session_state["chat"].append(item)
        render_chat_message(item)
    st.caption("Vérifie les chiffres de la réponse dans les résultats Python : un petit LLM peut mal les reformuler.")


def read_metrics(path):
    if not path.is_file():
        st.info(f"Fichier non disponible : {path.name}")
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Lecture impossible de {path.name} : {error}")
        return None


def page_experiments():
    st.header("Expérimentations scientifiques")
    st.subheader("TP5 — Comparaison des modèles")
    df = read_metrics(RESULTS / "final_metrics.csv")
    if df is not None:
        st.dataframe(df, hide_index=True)
        if {"modele", "horizon", "MAE"}.issubset(df.columns):
            horizons = df["horizon"].dropna().unique().tolist()
            if horizons:
                horizon = st.selectbox("Horizon de prévision", horizons)
                data = df[df["horizon"] == horizon]
                st.bar_chart(data, x="modele", y="MAE")
        st.caption("MAE : erreur absolue moyenne ; RMSE : racine de l'erreur quadratique moyenne (gCO₂/kWh). R² : coefficient de détermination. Plus MAE et RMSE sont faibles, mieux c'est.")
    st.subheader("TP7 — Apport du Tool use")
    st.write("A : Qwen3 seul · B : Qwen3 + carbone · C : Qwen3 + carbone et météo.")
    df = read_metrics(RESULTS / "tool_use_evaluation_metrics.csv")
    if df is None:
        st.caption("Termine l'étape 17, annote les réponses, puis lance python -m src.evaluate_agent summary.")
    else:
        st.dataframe(df, hide_index=True)
        if {"configuration", "n_questions"}.issubset(df.columns):
            complete = len(df) == 3 and set(df["configuration"]) == set("ABC") and (df["n_questions"] == 30).all()
            if not complete:
                st.info("Résultats partiels : les 30 questions par configuration ne sont pas toutes présentes.")
            for field, title in [("reussite", "Taux de réussite (%)"), ("hallucination", "Taux d'hallucinations (%)")]:
                score, count = field + "_pct", field + "_n"
                if {score, count}.issubset(df.columns) and df[score].notna().all() and (df[count] == df["n_questions"]).all():
                    st.write(title)
                    st.bar_chart(df, x="configuration", y=score)
                else:
                    st.info(f"{title} : annotations incomplètes ; graphique non affiché.")
            if "temps_moyen_s" in df.columns:
                st.write("Temps moyen de réponse (secondes)")
                st.bar_chart(df, x="configuration", y="temps_moyen_s")
        st.caption("Les colonnes *_n indiquent les dénominateurs. Les cas non évaluables ou non annotés ne sont pas comptés. Un taux d'hallucination faible n'implique pas que la tâche a été accomplie.")
    raw = RESULTS / "tool_use_evaluation.csv"
    if raw.is_file():
        st.download_button("Télécharger les résultats détaillés du TP7", raw.read_bytes(), raw.name, "text/csv")


def main():
    st.title("🌱 EcoTime")
    st.caption("Le meilleur moment pour consommer — BUT3 Informatique · TP5 et TP7")
    # load_model() doit être décorée par lru_cache dans predict.py (voir instructions).
    try:
        predict.load_model()
        st.sidebar.success("Modèle SARIMA chargé")
    except Exception as error:
        st.sidebar.error("Impossible de charger SARIMA")
        st.sidebar.exception(error)
    st.sidebar.caption(f"LLM : {MODEL} (Ollama local)")
    st.sidebar.markdown("Sources : [RTE éCO2mix](https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/) · [Open-Meteo](https://open-meteo.com/) · GeoNames.")
    pages = {"Prévisions": page_forecast, "Optimisation": page_optimization, "Assistant IA": page_assistant, "Expérimentations": page_experiments}
    selection = st.radio("Navigation", list(pages), horizontal=True, label_visibility="collapsed")
    pages[selection]()


if __name__ == "__main__":
    main()
