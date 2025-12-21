import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(layout="wide") # Opzionale: usa tutta la larghezza dello schermo

st.title("🌍 Dashboard Geografica Tweet")
dati_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"
df1 = pd.read_csv(f"{dati_dir}/qgeo.csv", sep=',', encoding='utf-8')
# ---------------------------

st.subheader("2. Mappa Interattiva (Plotly)")
st.write("Puoi zoomare, e i colori indicano il Sentiment. Passa il mouse sui punti!")

# Creazione della figura
fig = px.scatter_mapbox(
    df1,             # Il tuo dataframe
    lat="latitude",             # Nome della colonna latitudine
    lon="longitude",             # Nome della colonna longitudine
    #hover_name="Autore",   # Cosa appare in grassetto nel popup
    hover_data=["followers","event_date"], # Altri dati nel popup
    #color="Sentiment",     # COLORA i punti in base a una colonna!
    # Mappatura colori personalizzata (opzionale)
    #color_discrete_map={'Positivo': '#00CC96', 'Negativo': '#EF553B', 'Neutro': '#636EFA'},
    #size="followers",      # (Opzionale) Dimensione del punto in base ai followers
    size_max=15,           # Dimensione massima dei punti
    zoom=5,                # Livello di zoom iniziale (1 = mondo intero)
    height=800, # Altezza della mappa in pixel
    width=800,
    center={"lat": 29.7601, "lon": -95.3701}
)

# --- STILE DELLA MAPPA ---
# 'carto-positron' è uno stile chiaro e pulito gratuito.
# Altri stili gratuiti: 'open-street-map', 'carto-darkmatter'
fig.update_layout(mapbox_style="carto-positron")

# Rimuove i margini bianchi attorno alla mappa per un look più pulito
fig.update_layout(margin={"r":0,"t":0,"l":0,"b":0})

# Visualizza in Streamlit usando tutta la larghezza
st.plotly_chart(fig, use_container_width=True)