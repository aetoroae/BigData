import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

#TODO inserire un grafico lineare dei vari tipi di messaggi nel tempo
#TODO sistemare testo

#Nella mappa
#TODO inserire minimi follower mappa
#TODO inserire opzione emozione a AIDR classification
#TODO migliorare traiettoria tornado

#Nelle emozioni
#TODO dei rilevanti classificare ognuno dei tweet secondo un LLM

dati_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"

# --- CONFIGURAZIONE PAGINA ---
st.set_page_config(page_title="Dashboard Big Data", layout="wide")

# --- CARICAMENTO DATI (Meglio usare la cache per non ricaricare ogni volta) ---
@st.cache_data
def load_data(path):
    try:
        df = pd.read_csv(f"{dati_dir}/{path}", sep=',', encoding='utf-8')
        return df
    except FileNotFoundError:
        return None

def formattanumeri(numero):
    return  f"{numero:,}".replace(",", ".")

def make_donut(values, names, title,dfin,colori):
    fig = px.pie(
        dfin,
        values=values,
        names=names,
        hole=0.8,  # Questo crea l'effetto ciambella
        color=names,
        color_discrete_map=colori
    )
    # Aggiornamenti estetici per nascondere la legenda ingombrante e mettere il titolo
    fig.update_layout(
        title_text=title,
        title_x=0.5,  # Centra il titolo
        showlegend=False,
        margin=dict(t=20, b=160, l=0, r=0)
    )
    # Mettiamo le etichette dentro o vicino
    fig.update_traces(textposition='outside', textinfo='percent+label')
    return fig

#Colori
colors9 = {
    "donation_and_volunteering": "#FF6B6B", # Corallo Neon
    "relevant_information": "#FF9F43",      # Arancio Vitaminico
    "sympathy_and_support": "#FFE66D",      # Giallo Pastello
    "personal": "#55EFC4",                  # Menta Elettrico
    "caution_and_advice": "#4ECDC4",        # Turchese
    "infrastructure_and_utilities_damage": "#54A0FF", # Blu Elettrico
    "injured_or_dead_people": "#A29BFE",    # Lavanda
    "affected_individual": "#D6A2E8"        # Orchidea
}

colors1 = {
    "Rilevante":"#6C5CE7",
    "Irrilevante":"#FDCB6E"
}

colors2 = {
    "Originali":"#55EFC4",
    "Retweets":"#2D3436"
}


#Dati
df1 = load_data("q1_trend_giornaliero.csv")
df1.rename(columns={'count': 'Numero tweet', 'date': 'Data'}, inplace=True)
dfcat = load_data("q3_categorie.csv")
dfcat['Stato'] = dfcat['AIDRLabel'].apply(
        lambda x: 'Irrilevante' if x == 'not_related_or_irrelevant' else 'Rilevante'
    )
dfcatgrezzo = load_data("q3_categorie.csv")
dfcatpulite = dfcatgrezzo[dfcatgrezzo['AIDRLabel'] != 'not_related_or_irrelevant']

dftweet = load_data("q8_viral_tweets.csv")

dfdisastri = load_data("q5_danni_tempo.csv")

# --- BARRA LATERALE DI NAVIGAZIONE ---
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
    ["Home", "Mappa Tweet", "Analisi Sentimenti"]
)

st.sidebar.markdown("---")
st.sidebar.info("Progetto Big Data - Analisi Twitter")

# --- GESTIONE DELLE PAGINE ---

if pagina == "Home":
    # --- LA TUA DASHBOARD ATTUALE ---

    if df1 is not None and dftweet is not None:
        # 1. Titolo
        st.markdown("<h1 style='text-align: center;'>Progetto Big data</h1>", unsafe_allow_html=True)

        # Calcoli
        totale = df1['Numero tweet'].sum()
        totaleretweet = df1['retweet_count'].sum()
        totaleoriginali = totale - totaleretweet
        df_chart = pd.DataFrame({
            "Nomi": ["Retweets", "Originali"],
            "Valori": [totaleretweet, totaleoriginali]
        })

        st.title("Dashboard riassuntiva")

        # Colonne per metriche (estetica migliore)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="Tweet analizzati", value=formattanumeri(totale))
            st.plotly_chart(
                make_donut('total_tweets', 'Stato', "Tweets Totali",dfcat,colors1),
                use_container_width=True,
                height = 400,
                width = 400
            )
            st.plotly_chart(
                make_donut('total_tweets', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=400,
                width=400
            )
        with col2:
            st.metric(label="Retweet analizzati", value=formattanumeri(totaleretweet))
            st.plotly_chart(
                make_donut('retweet_count', 'Stato', "Retweets",dfcat,colors1),
                use_container_width=True,
                height = 400,
                width = 400
            )
            st.plotly_chart(
                make_donut('retweet_count', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=400,
                width=400
            )
        with col3:
            st.metric(label="Retweet analizzati", value=formattanumeri(totaleoriginali))
            st.plotly_chart(
                make_donut('original_count', 'Stato', "Tweets Originali",dfcat,colors1),
                use_container_width=True,
                height = 400,
                width = 400
            )
            st.plotly_chart(
                make_donut('original_count', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=400,
                width=400
            )
        st.plotly_chart(
            make_donut('Valori', 'Nomi', "Tweet/Retweet", df_chart, colors2),
            use_container_width=True,
            height=500,
            width=500
        )
        st.markdown("---")
        # 2. Grafico Plotly
        st.title("Tweet giornalieri: Uragano Harvey")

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
        st.markdown("---")
        st.title("Danni causati")
        fig = px.line(
            dfdisastri,
            x='event_date',
            y='count',
            title='Danni ad infrastrutture e servizi pubblici',
            markers=True,  # Aggiunge i pallini sui punti dati
            labels={'event_date': 'Data Evento', 'count': 'Numero di Tweet'}  # Rinomina le etichette assi
        )
        # 4. Visualizzazione
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("---")
        # Tweet virali
        st.title("I 20 tweet più virali")
        # 3. Visualizza
        with st.container(height=600, border=True):
            for index, row in dftweet.iterrows():
                st.markdown(f"### 🔥 Count: {row['retweet_count']}")
                st.write(row['tweet_text'])
                st.markdown("---")  # Linea separatrice
        # Fine tweet virali

    else:
        st.error("Errore: Il file CSV non è stato trovato. Controlla il percorso.")

elif pagina == "Mappa Tweet":

    import streamlit as st
    import pandas as pd
    import plotly.express as px

    st.title("Mappa tweet")
    st.write("Qui puoi inserire grafici sugli utenti più attivi, mappe geografiche, ecc.")

    # 1. Caricamento dati
    df2 = load_data("qgeo.csv")  # Assumo tu abbia una funzione load_data o usi read_csv

    # 2. CONVERSIONE FONDAMENTALE: Trasforma la colonna in datetime
    # Senza questo passaggio, lo slider e i filtri non funzioneranno
    df2["event_date"] = pd.to_datetime(df2["event_date"])

    # 3. CREAZIONE DELLO SLIDER (Range di date)
    # Calcoliamo la data minima e massima presenti nel file per impostare i limiti dello slider
    min_date = df2["event_date"].min().to_pydatetime()
    max_date = df2["event_date"].max().to_pydatetime()

    # Lo slider restituisce una tupla (inizio, fine)
    start_date, end_date = st.slider(
        "Seleziona intervallo temporale",
        min_value=min_date,
        max_value=max_date,
        value=(min_date, max_date),  # Imposta il range iniziale (tutto selezionato)
        format="DD/MM/YYYY"
    )

    # 4. FILTRAGGIO DEL DATAFRAME
    # Creiamo una "maschera" per tenere solo le righe nell'intervallo scelto
    mask = (df2["event_date"] >= start_date) & (df2["event_date"] <= end_date)
    df_filtered = df2.loc[mask]  # Questo è il dataframe filtrato da passare alla mappa!

    # Mostra quanti dati sono rimasti (utile per debug)
    st.write(f"Visualizzando {len(df_filtered)} tweet tra il {start_date.date()} e il {end_date.date()}")

    #Traiettoria uragano
    harvey_path_data = {
        'date': [
            '2017-08-23 12:00', '2017-08-24 12:00', '2017-08-25 00:00',
            '2017-08-25 18:00', '2017-08-26 03:00',  # Landfall a Rockport
            '2017-08-26 12:00', '2017-08-27 12:00', '2017-08-28 12:00',
            '2017-08-29 12:00', '2017-08-30 12:00'
        ],
        'lat': [21.5, 23.8, 24.8, 26.7, 27.8, 28.5, 29.0, 28.6, 28.1, 29.8],
        'lon': [-92.5, -93.5, -94.5, -96.0, -96.8, -97.2, -97.3, -96.4, -94.9, -93.5],
        'status': ['Tropical Depression', 'Tropical Storm', 'Hurricane Cat 1',
                   'Hurricane Cat 3', 'Hurricane Cat 4 (Landfall)',
                   'Hurricane Cat 1', 'Tropical Storm', 'Tropical Storm', 'Tropical Storm', 'Tropical Storm']
    }
    df_harvey = pd.DataFrame(harvey_path_data)
    df_harvey['date'] = pd.to_datetime(df_harvey['date'])

    # 5. CREAZIONE DELLA FIGURA (Usando df_filtered)
    fig = px.scatter_mapbox(
        df_filtered,  # <--- USARE IL DATAFRAME FILTRATO QUI
        lat="latitude",
        lon="longitude",
        hover_data=["followers", "event_date"],
        size_max=15,
        zoom=5,
        height=800,
        center={"lat": 29.7601, "lon": -95.3701}
    )

    # --- STILE DELLA MAPPA ---
    fig.update_layout(mapbox_style="carto-darkmatter")
    fig.update_layout(margin={"r": 0, "t": 0, "l": 0, "b": 0})

    fig.add_trace(go.Scattermapbox(
        lat=df_harvey['lat'],
        lon=df_harvey['lon'],
        mode='lines+markers',  # Linea + Punti
        name='Traiettoria Harvey',  # Nome nella legenda
        marker=go.scattermapbox.Marker(
            size=8,
            color='red'  # Colore dei punti della traiettoria
        ),
        line=dict(
            width=3,
            color='orange'  # Colore della linea
        ),
        text=df_harvey['status'],  # Testo al passaggio del mouse (cat 1, 2, ecc)
        hoverinfo='text+lat+lon'  # Cosa mostrare nel popup
    ))

    st.plotly_chart(fig, use_container_width=True)

elif pagina == "Analisi Sentimenti":
    st.title("Analisi del Sentiment")
    st.write("Qui puoi mostrare wordcloud o grafici a torta sul sentiment (Positivo/Negativo).")
    # Esempio segnaposto
    st.info("Sezione in costruzione...")

