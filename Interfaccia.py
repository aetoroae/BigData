import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# --- CONFIGURAZIONE PAGINA (Opzionale ma consigliata) ---
st.set_page_config(page_title="Dashboard Big Data", layout="wide")


# --- CARICAMENTO DATI (Meglio usare la cache per non ricaricare ogni volta) ---
@st.cache_data
def load_data():
    dati_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"
    try:
        df = pd.read_csv(f"{dati_dir}/q1_trend_giornaliero.csv", sep=',', encoding='utf-8')
        df.rename(columns={'count': 'Numero tweet', 'date': 'Data'}, inplace=True)
        return df
    except FileNotFoundError:
        return None


df1 = load_data()

# --- SIDEBAR (BARRA LATERALE) DI NAVIGAZIONE ---
st.sidebar.title("Menu Navigazione")
pagina = st.sidebar.radio(
    "Vai a:",
    ["Home Dashboard", "Analisi Utenti", "Analisi Sentiment"]
)

st.sidebar.markdown("---")
st.sidebar.info("Progetto Big Data - Analisi Twitter")

# --- GESTIONE DELLE PAGINE ---

if pagina == "Home Dashboard":
    # --- LA TUA DASHBOARD ATTUALE ---

    if df1 is not None:
        # 1. Titolo
        st.markdown("<h3 style='text-align: center;'>Progetto Big data</h3>", unsafe_allow_html=True)

        # Calcoli
        totale = df1['Numero tweet'].sum()
        valore_formattato = f"{totale:,}".replace(",", ".")

        st.title("Dashboard Vendite / Tweet")

        # Colonne per metriche (estetica migliore)
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Tweet analizzati", value=valore_formattato)

        st.markdown("---")

        # 2. Grafico Plotly
        st.markdown("<h3 style='text-align: center;'>Tweet giornalieri: Uragano Harvey</h3>", unsafe_allow_html=True)

        fig = px.line(
            df1,
            x='Data',
            y='Numero tweet',
            title="Trend Temporale",
            markers=True  # Aggiunge i pallini sulla linea
        )

        # Personalizzazione grafico (opzionale)
        fig.update_layout(xaxis_title="Data", yaxis_title="Volume Tweet")

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.error("Errore: Il file CSV non è stato trovato. Controlla il percorso.")

elif pagina == "Analisi Utenti":
    st.title("Analisi degli Utenti")
    st.write("Qui puoi inserire grafici sugli utenti più attivi, mappe geografiche, ecc.")
    # Esempio segnaposto
    st.bar_chart(np.random.randn(20, 3))

elif pagina == "Analisi Sentiment":
    st.title("Analisi del Sentiment")
    st.write("Qui puoi mostrare wordcloud o grafici a torta sul sentiment (Positivo/Negativo).")
    # Esempio segnaposto
    st.info("Sezione in costruzione...")
