import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

dati_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"


# --- CONFIGURAZIONE PAGINA (Opzionale ma consigliata) ---
st.set_page_config(page_title="Dashboard Big Data", layout="wide")

# --- CARICAMENTO DATI (Meglio usare la cache per non ricaricare ogni volta) ---
@st.cache_data
def load_data(path):
    try:
        df = pd.read_csv(f"{dati_dir}/{path}", sep=',', encoding='utf-8')
        return df
    except FileNotFoundError:
        return None

df1 = load_data("q1_trend_giornaliero.csv")
df1.rename(columns={'count': 'Numero tweet', 'date': 'Data'}, inplace=True)

# --- SIDEBAR (BARRA LATERALE) DI NAVIGAZIONE ---
st.sidebar.title("Menu Navigazione")
try:
    # Esempio: cerca un file "logo.png" nella tua cartella
    st.sidebar.image(f"{dati_dir}/logo.jpg", width=200)
except:
    # Se non trova l'immagine, non fa nulla o mostra un avviso (opzionale)
    pass
# -------------------------------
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

        #Heatmap
        df_heatmap = load_data("q7_heatmap.csv")
        print(df_heatmap.head())
        # --- 3. CREAZIONE HEATMAP ---
        # x = Colonne (Giorni)
        # y = Righe (Ore)
        # z = Colore (L'attributo Intensità)
        # nbinsy=24 assicura che ci siano 24 blocchi sulle righe (0-23 ore)
        fig_heat = px.density_heatmap(
            df_heatmap,
            x="date",
            y="hour",
            z="intensity",

            histfunc="sum",  # Somma l'intensità se ci sono più dati nella stessa ora
            title="Intensità Tweet per Fascia Oraria/Giorno (UTC -5)",
            nbinsy=24,  # Forza 24 bin sull'asse Y (le ore)
            color_continuous_scale="Inferno",  # Scala colori (provala anche "RdBu" o "Inferno")
            height=800
        )

        # Miglioriamo l'asse Y per mostrare tutte le ore
        fig_heat.update_layout(
            yaxis=dict(
                tickmode='linear',  # Mostra tutti i tick
                tick0=0,
                dtick=1,  # Un tick per ogni ora
                range=[0, 23],
                title="Ora del Giorno (0-23)",
            ),
            xaxis_title="Data"
        )

        st.plotly_chart(fig_heat, use_container_width=True)

    else:
        st.error("Errore: Il file CSV non è stato trovato. Controlla il percorso.")

elif pagina == "Analisi Utenti":

    st.title("Mappa tweet",text_alignment="center")
    st.write("Qui puoi inserire grafici sugli utenti più attivi, mappe geografiche, ecc.")
    df2 = load_data("qgeo.csv")
    # Creazione della figura
    fig = px.scatter_mapbox(
        df2,  # Il tuo dataframe
        lat="latitude",  # Nome della colonna latitudine
        lon="longitude",  # Nome della colonna longitudine
        # hover_name="Autore",   # Cosa appare in grassetto nel popup
        hover_data=["followers", "event_date"],  # Altri dati nel popup
        # color="Sentiment",     # COLORA i punti in base a una colonna!
        # Mappatura colori personalizzata (opzionale)
        # color_discrete_map={'Positivo': '#00CC96', 'Negativo': '#EF553B', 'Neutro': '#636EFA'},
        # size="followers",      # (Opzionale) Dimensione del punto in base ai followers
        size_max=15,  # Dimensione massima dei punti
        zoom=5,  # Livello di zoom iniziale (1 = mondo intero)
        height=800,  # Altezza della mappa in pixel
        width=800,
        center={"lat": 29.7601, "lon": -95.3701}
    )

    # --- STILE DELLA MAPPA ---
    # 'carto-positron' è uno stile chiaro e pulito gratuito.
    # Altri stili gratuiti: 'open-street-map', 'carto-darkmatter'
    fig.update_layout(mapbox_style="carto-positron")

    # Rimuove i margini bianchi attorno alla mappa per un look più pulito
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})

    # Visualizza in Streamlit usando tutta la larghezza
    st.plotly_chart(fig, use_container_width=True)

    st.slider(label="Slider data",min_value=0, max_value=100, value=100, step=1)

elif pagina == "Analisi Sentiment":
    st.title("Analisi del Sentiment")
    st.write("Qui puoi mostrare wordcloud o grafici a torta sul sentiment (Positivo/Negativo).")
    # Esempio segnaposto
    st.info("Sezione in costruzione...")

