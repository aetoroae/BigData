import altair as alt
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

dati_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata/Risultati"

#Configurazione pagina
st.set_page_config(page_title="Dashboard Big Data", layout="wide")

#Funzioni di utilità
#Caricamento dati in cache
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
        margin=dict(t=20, b=240, l=0, r=0)
    )
    #Mettiamo le etichette dentro o vicino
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

#Caricamento dai nei vari dataframe
df1 = load_data("q1_trend_giornaliero.csv")
df1.rename(columns={'count': 'Numero tweet', 'date': 'Data'}, inplace=True)

df11 = load_data("q11_trend_giornaliero.csv")
df11.rename(columns={'count': 'Numero tweet', 'date': 'Data'}, inplace=True)

dfcat = load_data("q3_categorie.csv")
dfcat['Stato'] = dfcat['AIDRLabel'].apply(lambda x: 'Irrilevante' if x == 'not_related_or_irrelevant' else 'Rilevante')

dfcatgrezzo = load_data("q3_categorie.csv")
dfcatpulite = dfcatgrezzo[dfcatgrezzo['AIDRLabel'] != 'not_related_or_irrelevant']

dftweet = load_data("q8_viral_tweets.csv")
dfdisastri = load_data("q5_danni_tempo.csv")
df_aidrcat = load_data("q_category_stats.csv")
dfluoghi = load_data("q4_critical.csv")
dfluoghi = dfluoghi.sort_values(by='count', ascending=False)

#Dati sulla traiettoria dell'uragano hardcodati per comodità
harvey_data = {
        'date': ['2017-08-24', '2017-08-25', '2017-08-26', '2017-08-27', '2017-08-28', '2017-08-29', '2017-08-30'],
        'lat': [24.0, 26.0, 27.8, 29.0, 28.5, 28.0, 30.0],
        'lon': [-93.0, -95.5, -97.0, -97.5, -96.0, -94.5, -93.5],
        'stage': ['Tempesta Tropicale', 'Uragano Cat 2', 'Uragano Cat 4 (Landfall)', 'Tempesta Tropicale (Stallo)',
                  'Tempesta Tropicale', 'Tempesta Tropicale (Golfo)', 'Landfall Louisiana']
    }
df_harvey = pd.DataFrame(harvey_data)

#Slidebar
st.sidebar.title("Barra navigazione")

#Caricamento immagine
try:
    st.sidebar.image(f"{dati_dir}/logo.jpg", width=200)
except:
    #Se non la trova non la carica
    pass

#Selettore di pagina
pagina = st.sidebar.radio(
    "Vai a:",
    ["Home", "Mappa Tweet", "Analisi Sentimenti"]
)
st.sidebar.markdown("---")

#Ogni opzione dell'if si riferisce ad una singola pagina

if pagina == "Home":

    #Un controllo sui dati
    if df1 is not None and dftweet is not None:
        #Titolo della pagina
        st.markdown("<h1 style='text-align: center;'>Progetto Big data: Analisi del dataset sui tweet riguardanti l'uragano Harvey</h1>", unsafe_allow_html=True)

        #Calcoli della somma dei tweet per le varie categorie
        totale = df1['Numero tweet'].sum()
        totaleretweet = df1['retweet_count'].sum()
        totaleoriginali = totale - totaleretweet
        df_chart = pd.DataFrame({
            "Nomi": ["Retweets", "Originali"],
            "Valori": [totaleretweet, totaleoriginali]
        })

        st.title("Dashboard riassuntiva")
        #Colonne per metriche, 2 diagrammi contenenti tweet utili dai non utili e di quelli utili un'analisi sulle Label
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="Tweet analizzati", value=formattanumeri(totale))
            st.plotly_chart(
                make_donut('total_tweets', 'Stato', "Tweets Totali",dfcat,colors1),
                use_container_width=True,
                height = 500,
                width = 500
            )
            st.plotly_chart(
                make_donut('total_tweets', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=500,
                width=500
            )
        with col2:
            st.metric(label="Retweet analizzati", value=formattanumeri(totaleretweet))
            st.plotly_chart(
                make_donut('retweet_count', 'Stato', "Retweets",dfcat,colors1),
                use_container_width=True,
                height = 500,
                width = 500
            )
            st.plotly_chart(
                make_donut('retweet_count', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=500,
                width=500
            )
        with col3:
            st.metric(label="Tweet originali analizzati", value=formattanumeri(totaleoriginali))
            st.plotly_chart(
                make_donut('original_count', 'Stato', "Tweets Originali",dfcat,colors1),
                use_container_width=True,
                height = 500,
                width = 500
            )
            st.plotly_chart(
                make_donut('original_count', 'AIDRLabel', "Tweets Originali", dfcatpulite, colors9),
                use_container_width=True,
                height=500,
                width=500
            )

        #Diagramma sul rapporto tra tweet e retweet
        st.plotly_chart(
            make_donut('Valori', 'Nomi', "Tweet/Retweet", df_chart, colors2),
            use_container_width=True,
            height=600,
            width=600
        )
        st.divider()

        st.title("Analisi della frequenza dei tweet per giorno/ora")

        #Grafico lineare sui tweet giornalieri
        fig = px.line(
            df11,
            x='Data',
            y='Numero tweet',
            title="Trend Temporale",
            markers=True  # Aggiunge i pallini sulla linea
        )
        fig.update_layout(xaxis_title="Data", yaxis_title="Volume Tweet")
        st.plotly_chart(fig, use_container_width=True)

        #Heatmap per visualizzare ciò che succede per ora nei vari giorni
        df_heatmap = load_data("q7_heatmap.csv")
        fig_heat = px.density_heatmap(
            df_heatmap,
            x="date",
            y="hour",
            z="intensity",
            histfunc="sum",  # Somma l'intensità se ci sono più dati nella stessa ora
            title="Intensità Tweet per Fascia Oraria/Giorno (UTC -5)",
            nbinsy=24,
            color_continuous_scale="Inferno",
            height=800
        )

        #Miglioriamo l'asse Y per mostrare tutte le ore
        fig_heat.update_layout(
            yaxis=dict(
                tickmode='linear',
                tick0=0,
                dtick=1,
                range=[0, 23],
                title="Ora del Giorno (0-23)",
            ),
            xaxis_title="Data"
        )
        st.plotly_chart(fig_heat, use_container_width=True)

        #Grafico sul trend delle varie categorie
        fig = px.line(
            df_aidrcat,
            x='event_date',
            y='total_count',
            color='AIDRLabel',
            title='Analisi Trend per Categoria',
            markers=True,
            labels={
                'event_date': 'Data Evento',
                'total_count': 'Numero di Tweet',
                'AIDRLabel': 'Categoria'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
        st.divider()

        # Tweet virali
        st.title("I 20 tweet più virali")
        with st.container(height=600, border=True):
            for index, row in dftweet.iterrows():
                st.markdown(f"### 🔥 Count: {row['retweet_count']}, AIDRLabel: {row['AIDRLabel']}, Emozione: {row['emotion']}")
                st.write(row['tweet_text'])
                st.divider()

        st.divider()

        #Diagramma sui luoghi con più danni
        st.title("Luoghi con più tweet riguardanti: danni, morti e feriti")
        chart = alt.Chart(dfluoghi).mark_bar().encode(
            x='count',
            y=alt.Y('place_name', sort='-x'),
        ).properties(
            height=600
        )
        st.altair_chart(chart, use_container_width=True)

        st.divider()
    else:
        st.error("Errore: Il file CSV non è stato trovato. Controlla il percorso.")

elif pagina == "Mappa Tweet":

    dfgeo=load_data("qgeo.csv")
    # Aggiunta ID univoco sicura
    dfgeo = dfgeo.copy()
    dfgeo['id_univoco'] = dfgeo.index

    # --- SIDEBAR ---
    st.sidebar.header("Filtri Visualizzazione")

    # Checkbox per la traiettoria
    show_hurricane = st.sidebar.checkbox("🌪️ Mostra Traiettoria Harvey", value=True)

    color_option = st.sidebar.radio(
        "Colora in base a:",
        options=["AIDRLabel", "emotion"],
        format_func=lambda x: "Etichetta AIDR" if x == "AIDRLabel" else "Emozione"
    )

    retweet_filter = st.sidebar.radio(
        "Filtra Retweet:",
        options=["Tutti", "Solo Retweet", "Solo Tweet Originali"]
    )

    # Slider Follower
    min_f = int(dfgeo['followers'].min()) if not dfgeo.empty else 0
    max_f = int(dfgeo['followers'].max()) if not dfgeo.empty else 100
    min_followers = st.sidebar.slider("Minimo Follower:", min_value=min_f, max_value=max_f, value=0)

    date_mode = st.sidebar.radio("Periodo:", options=["Tutta la durata", "Data specifica"])

    # --- FILTRAGGIO ---
    df_filtered = dfgeo[dfgeo['followers'] >= min_followers]

    if retweet_filter == "Solo Retweet":
        df_filtered = df_filtered[df_filtered['is_retweet'] == True]
    elif retweet_filter == "Solo Tweet Originali":
        df_filtered = df_filtered[df_filtered['is_retweet'] == False]

    if date_mode == "Data specifica":
        available_dates = sorted(df_filtered['event_date'].unique())
        if available_dates:
            selected_date = st.sidebar.select_slider("Seleziona data:", options=available_dates)
            df_filtered = df_filtered[df_filtered['event_date'] == selected_date]

    # --- VISUALIZZAZIONE MAPPA ---
    st.title("📍 Mappa Tweet & Uragano Harvey")

    col1, col2 = st.columns(2)
    col1.metric("Tweet visualizzati", len(df_filtered))
    col2.metric("Utenti unici", df_filtered['nickname'].nunique())

    if not df_filtered.empty:
        try:
            # 1. Creiamo la mappa base con i TWEET (Plotly Express)
            fig = px.scatter_mapbox(
                df_filtered,
                lat="latitude",
                lon="longitude",
                color=color_option,
                size_max=15,
                zoom=5,
                center={"lat": 29.7, "lon": -95.3},  # Centrato su Houston
                hover_data=["nickname", "followers"],
                custom_data=["id_univoco"],
                title=f"Distribuzione ({color_option})",
                height=600
            )

            # 2. Aggiungiamo la TRAIETTORIA URAGANO (Plotly Graph Objects) se la checkbox è attiva
            if show_hurricane:
                fig.add_trace(go.Scattermapbox(
                    mode="lines+markers",
                    lon=df_harvey['lon'],
                    lat=df_harvey['lat'],
                    marker={'size': 10, 'color': 'red'},
                    line={'width': 4, 'color': 'red'},
                    name="Traiettoria Harvey",
                    hoverinfo='text',
                    hovertext=df_harvey['stage'] + '<br>' + df_harvey['date']
                ))

            fig.update_layout(mapbox_style="carto-darkmatter")
            fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
            fig.update_layout(legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01))

            # Interattività
            event = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points")

            # --- GESTIONE CLICK SUI TWEET ---
            st.subheader("Dettagli Tweet Selezionati")
            selected_points = event.selection.get("points", []) if event and "selection" in event else []

            if selected_points:
                # Filtriamo solo i punti che hanno un customdata (i tweet). La traiettoria non ha customdata [id], quindi non darà errore.
                selected_indices = []
                for p in selected_points:
                    # Controlliamo se è un punto del dataset tweet (curveNumber 0 solitamente, o controlliamo customdata)
                    if "customdata" in p:
                        selected_indices.append(p["customdata"][0])

                selected_rows = dfgeo[dfgeo['id_univoco'].isin(selected_indices)]

                if not selected_rows.empty:
                    st.info(f"Selezionati: {len(selected_rows)}")
                    for _, row in selected_rows.iterrows():
                        with st.container():
                            st.markdown("---")
                            c1, c2 = st.columns([1, 4])
                            with c1:
                                st.markdown(f"**👤 {row['nickname']}**")
                                st.caption(f"Data: {row['event_date']}")
                                if row['is_retweet']:
                                    st.badge("Retweet")
                            with c2:
                                st.markdown(f"##### {row['tweet_text']}")
                                st.markdown(f"**Info:** `{row['emotion']}`")
            else:
                st.info(
                    "👆 Clicca su un pallino colorato (tweet) per vedere i dettagli. La linea rossa indica il percorso dell'uragano.")

        except Exception as e:
            st.error(f"Errore generazione mappa: {e}")
    else:
        st.warning("Nessun dato con questi filtri.")

elif pagina == "Analisi Sentimenti":

    dfemozioni = load_data("q_emotion_stats.csv")

    # --- SECURITY CHECK: Riconvertiamo per sicurezza fuori dalla cache ---
    # Questo risolve il problema se la cache contiene vecchi dati formattati male
    dfemozioni['event_date'] = pd.to_datetime(dfemozioni['event_date'])

    # --- 2. SIDEBAR (FILTRI) ---
    st.sidebar.header("Filtri e Opzioni")

    # Selezione Metrica
    metric_options = {
        'Totale': 'total_count',
        'Tweet Originali': 'original_count',
        'Retweet': 'retweet_count'
    }
    selected_metric_label = st.sidebar.selectbox("Seleziona Metrica", list(metric_options.keys()))
    selected_metric = metric_options[selected_metric_label]

    # Selezione Emozioni
    all_emotions = sorted(dfemozioni['emotion'].unique())
    selected_emotions = st.sidebar.multiselect(
        "Seleziona Emozioni da visualizzare",
        all_emotions,
        default=all_emotions
    )

    # Filtro del DataFrame
    df_filtered = dfemozioni[dfemozioni['emotion'].isin(selected_emotions)]

    # --- 3. MAIN PAGE ---
    st.title("📊 Analisi Temporale Emozioni")
    st.markdown(f"Visualizzazione dei dati per: **{selected_metric_label}**")

    # --- CONTROLLO ANTI-ERRORE ---
    if df_filtered.empty:
        st.warning("⚠️ Nessun dato da visualizzare. Seleziona almeno un'emozione dalla barra laterale.")
        st.stop()
    # -----------------------------

    # KPI Generali
    total_volume = df_filtered[selected_metric].sum()
    top_emotion = df_filtered.groupby('emotion')[selected_metric].sum().idxmax()
    top_day = df_filtered.groupby('event_date')[selected_metric].sum().idxmax().strftime('%d %b %Y')

    col1, col2, col3 = st.columns(3)
    col1.metric("Volume Totale (Selezione)", f"{total_volume:,}")
    col2.metric("Emozione Dominante", top_emotion.capitalize())
    col3.metric("Giorno di Picco", top_day)

    st.divider()

    # --- 4. GRAFICO 1: TIME SERIES ---
    st.subheader("📈 Andamento nel Tempo")

    fig_line = px.line(
        df_filtered,
        x='event_date',
        y=selected_metric,
        color='emotion',
        markers=True,
        title=f"Evoluzione giornaliera ({selected_metric_label})",
        labels={'event_date': 'Data', selected_metric: 'Conteggio', 'emotion': 'Emozione'},
        template="plotly_white"
    )
    fig_line.update_layout(xaxis_title="", hovermode="x unified")
    st.plotly_chart(fig_line, use_container_width=True)

    # --- 5. GRAFICO 2: DONUT CHART (CIAMBELLA) ---
    st.subheader("Distribuzione emozioni🍩")

    df_grouped = df_filtered.groupby('emotion')[selected_metric].sum().reset_index().sort_values(by=selected_metric,
                                                                                                 ascending=False)
    fig_donut = px.pie(
        df_grouped,
        names='emotion',
        values=selected_metric,
        color='emotion',
        hole=0.4,  # Questo parametro trasforma la torta in ciambella
        title=f"Quote Totali ({selected_metric_label})",
        labels={'emotion': 'Emozione', selected_metric: 'Conteggio'}
    )
    fig_donut.update_traces(textposition='inside', textinfo='percent+label')
    st.plotly_chart(fig_donut, use_container_width=True,
                    width=700, height=700)

    st.divider()

    # --- 6. GRAFICO 3: 100% STACKED BAR CHART ---
    st.subheader("📊 Composizione Percentuale Giornaliera")

    fig_bar_pct = px.bar(
        df_filtered,
        x='event_date',
        y=selected_metric,
        color='emotion',
        title=f"Peso relativo delle emozioni per giorno ({selected_metric_label})",
        labels={
            'event_date': 'Data',
            selected_metric: 'Percentuale (%)',
            'emotion': 'Emozione'
        },
        template="plotly_white"
    )

    # Questa è la parte magica: imposta le barre al 100%
    fig_bar_pct.update_layout(
        barmode='stack',
        barnorm='percent',
        xaxis_title="",
        yaxis_title="Percentuale (%)"
    )

    # Opzionale: Formattazione tooltip per vedere il valore preciso
    fig_bar_pct.update_traces(hovertemplate='%{y:.1f}%')

    st.plotly_chart(fig_bar_pct, use_container_width=True)

    st.divider()