#Librerie

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, coalesce, explode, when
import streamlit as st
import pandas as pd
import numpy as np


#Caricamento del dataset

spark = SparkSession.builder \
    .appName("DisasterTweetsIngestion") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

# L'asterisco *.gz dice a Spark di prendere tutti i file compressi in quella cartella.
path_input = "C:/Users/Cristian Trofusha/Desktop/Bigdata/DisastriNaturali/170826213907_hurricane_harvey_2017_20170827_vol-1.json.gz"
image = "C:/Users/Cristian Trofusha/Desktop/Bigdata/sidebar.jpg"

print("Inizio lettura JSON...")
# Spark inferisce lo schema leggendo un campione dei file.
# Se vuoi forzare la lettura di tutto per lo schema usa .option("samplingRatio", 1.0)
df_raw = spark.read.json(path_input)

# 2. Controllo rapido
print(f"Schema inferito:")
df_raw.printSchema()

# --- TRASFORMAZIONE: DA RAW (Bronze) A PULITO (Silver) ---

# 1. Definiamo il formato data strano usato da Twitter
# Esempio reale nei tuoi dati: "Sun Aug 27 12:29:14 +0000 2017"
#twitter_date_format = "EEE MMM dd HH:mm:ss Z yyyy"

print("Inizio trasformazione e pulizia dati...")

# Creiamo la tabella "Essenziale"
df_essential = df_raw.select(
    # 1. TEMPO
    to_timestamp(col("created_at"), "EEE MMM dd HH:mm:ss Z yyyy").alias("data"),

    # 2. CONTENUTO (Prendi il testo lungo, se manca prendi quello corto)
    coalesce(col("extended_tweet.full_text"), col("text")).alias("messaggio"),

    # 3. LUOGO (Priorità al luogo del tweet, poi quello del profilo)
    coalesce(col("place.full_name"), col("user.location")).alias("luogo"),

    # 4. IMMAGINI (Prendi la prima foto se c'è)
    col("extended_entities.media.media_url")[0].alias("foto_url"),

    # 5. CONTESTO (Flag Retweet e Nome Disastro)
    when(col("retweeted_status").isNotNull(), True).otherwise(False).alias("is_retweet"),
    col("aidr.crisis_name").alias("disastro"),

    # 6. AUTORE
    col("user.screen_name").alias("autore"),
    col("user.followers_count").alias("followers")
)

# Metti in cache e GUARDA SOLO QUESTO
df_essential.cache()

#Interfaccia grafica
# 1. Titolo e Intestazione
st.title('📊 La mia prima Dashboard con Streamlit')
st.markdown("""
Questa è un'app demo per visualizzare dati. 
Puoi modificare i parametri nella barra laterale per aggiornare i grafici in tempo reale.
""")

@st.cache_data
def get_data():
    date_rng = pd.date_range(start='1/1/2024', end='1/04/2024', freq='H')
    df = pd.DataFrame(date_rng, columns=['date'])
    df['vendite'] = np.random.randint(0, 100, size=(len(date_rng)))
    df['profitto'] = np.random.randint(0, 100, size=(len(date_rng))) + df['vendite'] * 0.5
    return df




