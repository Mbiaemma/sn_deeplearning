import os
import requests
import pandas as pd
import streamlit as st

st.set_page_config(page_title="ML — Vegetables & CVX", page_icon="📊", layout="wide")
API_URL = st.sidebar.text_input(
    "URL de l'API Render",
    value=os.getenv("API_URL", "https://VOTRE-API.onrender.com")
).rstrip("/")

st.title("Plateforme de prédiction — Deep Learning")
st.caption("Classification d'images de légumes et prévision du prix de Chevron (CVX).")

tab_veg, tab_cvx = st.tabs(["🥕 Classification des légumes", "📈 Prévision CVX"])

with tab_veg:
    st.subheader("Classification d'une ou plusieurs images")
    uploads = st.file_uploader(
        "Choisir des images",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
    )
    if uploads:
        cols = st.columns(min(4, len(uploads)))
        for i, uploaded in enumerate(uploads):
            with cols[i % len(cols)]:
                st.image(uploaded, caption=uploaded.name, use_container_width=True)

        if st.button("Lancer la classification", type="primary"):
            try:
                files = [
                    ("files", (f.name, f.getvalue(), f.type or "image/jpeg"))
                    for f in uploads
                ]
                response = requests.post(
                    f"{API_URL}/vegetables/predict/batch",
                    files=files,
                    timeout=180,
                )
                response.raise_for_status()
                results = response.json()["predictions"]
                for result in results:
                    if "error" in result:
                        st.error(f"{result['filename']}: {result['error']}")
                        continue
                    st.markdown(f"**{result['filename']} — {result['predicted_class']}**")
                    st.progress(result["confidence"])
                    st.caption(f"Confiance : {result['confidence']:.2%}")
                    st.bar_chart(
                        pd.DataFrame.from_dict(
                            result["probabilities"], orient="index", columns=["Probabilité"]
                        )
                    )
            except requests.RequestException as exc:
                st.error(f"Erreur de communication avec l'API : {exc}")

with tab_cvx:
    st.subheader("Prévision du cours de CVX")
    horizon_label = st.radio(
        "Horizon de prévision",
        ["Une semaine ouvrée (5 séances)", "Un mois ouvré (21 séances)"],
        horizontal=True,
    )
    horizon = 5 if horizon_label.startswith("Une semaine") else 21
    st.info("Les prévisions utilisent le LSTM entraîné dans le notebook et les dernières données CVX de Yahoo Finance.")
    if st.button("Générer la prévision", type="primary"):
        try:
            response = requests.post(
                f"{API_URL}/cvx/forecast",
                json={"horizon": horizon},
                timeout=180,
            )
            response.raise_for_status()
            data = response.json()
            st.metric("Dernier cours observé", f"${data['last_observed_close_usd']:.2f}")
            st.caption(f"Dernière observation : {data['last_observed_date']}")
            forecast_df = pd.DataFrame(data["predictions"])
            forecast_df["date"] = pd.to_datetime(forecast_df["date"])
            st.line_chart(forecast_df.set_index("date")["predicted_close"])
            st.dataframe(forecast_df, use_container_width=True)
            st.warning(data["disclaimer"])
        except requests.RequestException as exc:
            st.error(f"Erreur de communication avec l'API : {exc}")

st.sidebar.divider()
if st.sidebar.button("Vérifier l'état de l'API"):
    try:
        health = requests.get(f"{API_URL}/health", timeout=20)
        st.sidebar.json(health.json())
    except requests.RequestException as exc:
        st.sidebar.error(str(exc))
