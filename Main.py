#Librerie di sistema
import os
import sys



# Configurazione ambiente Hadoop per Windows, da disattivare su Linux o Macos
os.environ['PYSPARK_PYTHON'] = sys.executable
os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
os.environ['PYSPARK_SUBMIT_ARGS'] = '--driver-memory 8g pyspark-shell'
os.environ['HADOOP_HOME'] = "C:\\hadoop"
sys.path.append("C:\\hadoop\\bin")
curr_path = os.environ.get('PATH')
os.environ['PATH'] = f"C:\\hadoop\\bin;{curr_path}"

#Librerie
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import TimestampType, StructField, StructType, StringType, FloatType
from pyspark.sql.functions import pandas_udf
from transformers import pipeline
import pandas as pd
import torch

# Verifichiamo se la GPU è vista da Spark/Python
print(f"GPU Disponibile: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Nome GPU: {torch.cuda.get_device_name(0)}")


# --- DEFINIZIONE UDF PER GPU ---
@pandas_udf(StringType())
def classify_emotion_gpu(texts: pd.Series) -> pd.Series:
    from transformers import pipeline

    # device=0 forza l'uso della tua GTX 1060
    # Se per caso la GPU non va, mette -1 (CPU)
    device = 0 if torch.cuda.is_available() else -1

    # Carichiamo il modello.
    # 'distilroberta' è perfetto per la 1060: veloce e occupa poca VRAM (<1GB)
    classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1,
        truncation=True,
        batch_size=128,  # La 1060 6GB regge bene batch da 64 o 128
        device=device
    )

    # Inferenza
    predictions = classifier(texts.tolist())

    # Estrazione label
    return pd.Series([pred[0]['label'] for pred in predictions])
# Creazione contesto spark
spark = SparkSession.builder \
    .appName("DisasterTweetsIngestion") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

#Path dati

#Utilizzo * per raccogliere i tanti file JSON
path_input_json = "C:/Users/Cristian Trofusha/Desktop/Bigdata/DisastriNaturali/*.gz"
#Considero a parte l'unico file tabellare
path_input_csv = "C:/Users/Cristian Trofusha/Desktop/Bigdata/DisastriNaturali/harvey_data_2017_aidr_classification.txt"
#Cartella dei risultati
output_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"

#Confidenza sull'AIDR, considerando 10 le categorie totali un predittore casuale avrebbe una confidence di 0.1
MIN_CONFIDENCE = 0.2

print("--- 1. LETTURA JSON (Contenuto e Luoghi) ---")
df = spark.read.json(path_input_json)

#Stampo lo schema
print("Schema grezzo")
print(df.schema)

#Pulizia JSON: è pieno di campi inutili ai fini dell'analisi
print("Pulizia dati")
df_cleaned = df.withColumn(
    "tweet_text",
    F.coalesce(
        # 1. Se è un RETWEET LUNGO, prendi il testo completo dall'oggetto originale
        F.col("retweeted_status.extended_tweet.full_text"),

        # 2. Se è un RETWEET NORMALE, prendi il testo normale dall'oggetto originale
        F.col("retweeted_status.text"),

        # 3. Se è un TWEET LUNGO (non retweet), prendi il testo esteso
        F.col("extended_tweet.full_text"),

        # 4. Altrimenti prendi il testo base (spesso tagliato se non si trova nulla sopra)
        F.col("text")
    )
).withColumn(
    "created_at_ts",
    F.from_utc_timestamp(
        F.to_timestamp(F.col("created_at"), "EEE MMM dd HH:mm:ss ZZZZ yyyy"),
        "America/Chicago"
    )
).select(
    F.col("id_str").alias("json_id"),
    F.col("created_at_ts"),
    F.to_date(F.col("created_at_ts")).alias("event_date"),
    F.hour(F.col("created_at_ts")).alias("hour"),
    F.when(F.col("retweeted_status").isNotNull(), True).otherwise(False).alias("is_retweet"),
    F.col("tweet_text"),
    F.col("place.full_name").alias("place_name"),
    F.col("coordinates.coordinates")[1].alias("latitude"),
    F.col("coordinates.coordinates")[0].alias("longitude"),
    F.col("user.followers_count").alias("followers")
)

#Lettura del CSV contenente le etichette AIDR
csv_schema = StructType([
    StructField("TweetID", StringType(), True),
    StructField("Date", StringType(), True),
    StructField("AIDRLabel", StringType(), True),
    StructField("AIDRConfidence", FloatType(), True)
])

#Lettura delle labels del csv
df_labels = spark.read \
    .option("header", "true") \
    .option("sep", "\t") \
    .schema(csv_schema) \
    .csv(path_input_csv)

# Eseguiamo la join.
# drop(df_labels.Date) elimina la colonna 'Date' del CSV per sicurezza dopo l'unione per evitare conflitti
df_master = df_cleaned.join(
    df_labels,
    F.col("json_id") == F.col("TweetID"),
    "inner"
).drop(df_labels.Date)

print("--- CLASSIFICAZIONE EMOZIONI (Ultra-Ottimizzata: Deduplica Testi) ---")

# 1. FILTRO PRELIMINARE (Come prima: Solo Rilevanti)
df_relevant_subset = df_master.filter(
    (F.col("AIDRConfidence") >= MIN_CONFIDENCE) &
    (F.col("AIDRLabel") != "not_related_or_irrelevant") &
    (F.col("AIDRLabel").isNotNull())
)

# 2. DEDUPLICAZIONE
# Invece di passare tutto, creiamo un dataframe di soli testi UNICI.
# Se un messaggio è stato retwittato 5000 volte, la GPU lo calcolerà 1 volta sola.
df_unique_texts = df_relevant_subset.select("tweet_text").distinct()

# Ripartizioniamo i testi unici per la GPU
df_unique_repart = df_unique_texts.coalesce(2)

print("Inizio classificazione su testi unici...")

# 3. CALCOLO AI SU TESTI UNICI
df_unique_classified = df_unique_repart.withColumn(
    "emotion",
    classify_emotion_gpu(F.col("tweet_text"))
)

# 4. PROPAGAZIONE DEL RISULTATO (JOIN)
# Riuniamo i risultati al dataset principale usando il testo come chiave.
# Questo "copia" l'emozione calcolata su tutti i retweet che hanno quel testo.
df_master_emotions = df_relevant_subset.join(
    df_unique_classified,
    on="tweet_text",
    how="left"
)

# 5. CACHE & COUNT
df_final = df_master_emotions.cache()

# Count per forzare l'esecuzione
count_reale = df_final.count()
count_unici = df_unique_classified.count()

print(f"Totale Tweet analizzati (inclusi retweet): {count_reale}")
print(f"Chiamate effettive alla GPU (Testi Unici): {count_unici}")
print(f"Risparmio di calcolo: {count_reale - count_unici} tweet evitati!")

#Cache per velocizzare
df_master.cache()

#Esecuzione delle query

print("Calcolo Query 1 (Trend Giornaliero)")
q1_daily_trend = df_cleaned.groupBy("event_date").agg(
    #1. Conteggio totale dei tweet per giorno (equivalente al tuo precedente .count())
    F.count("*").alias("count"),

    #2. Conteggio dei soli retweet
    # Somma 1 se la colonna 'is_retweet' è True, altrimenti 0
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date")

print("Calcolo Query 2 (Zoom Orario sul picco)")
if q1_daily_trend.count() > 0:
    peak_date_row = q1_daily_trend.orderBy(F.desc("count")).first()
    peak_date = peak_date_row["event_date"]

    # Filtriamo su 'event_date'
    q2_hourly_zoom = df_master.filter(F.col("event_date") == peak_date) \
        .groupBy("hour") \
        .count() \
        .orderBy("hour")
else:
    q2_hourly_zoom = spark.createDataFrame([], schema=StructType(
        [StructField("hour", StringType()), StructField("count", StringType())]))

print("Calcolo Query 3 (Distribuzione Categorie)")
q3_category_dist = df_master \
    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE) \
    .groupBy("AIDRLabel") \
    .agg(
    # 1. Totale complessivo
    F.count("*").alias("total_tweets"),

    # 2. Conteggio solo Retweet (somma 1 se is_retweet è True)
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count"),

    # 3. Conteggio solo Originali (somma 1 se is_retweet è False)
    F.sum(F.when(F.col("is_retweet") == False, 1).otherwise(0)).alias("original_count")
) \
    .orderBy(F.desc("total_tweets"))

print("Calcolo Query 4 (Luoghi Critici)")
critical_labels = ["injured_or_dead_people", "infrastructure_and_utilities_damage"]

#Query disattiva per imprecisione
#q4_critical_locations = df_master \
#    .filter(F.col("place_name").isNotNull()) \
#    .filter(F.col("AIDRLabel").isin(critical_labels)) \
#    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE) \
#    .groupBy("place_name", "AIDRLabel") \
#    .count() \
#    .orderBy(F.desc("count")) \
#    .limit(100)

print("Calcolo Query 5 (Danni nel tempo)")
q5_damage_over_time = df_master \
    .filter(F.col("AIDRLabel") == "infrastructure_and_utilities_damage") \
    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE)\
    .groupBy("event_date") \
    .count() \
    .orderBy("event_date")

#Query disattivata per query più generale
#print("Calcolo Query 6 (Empatia vs Danni)...")
#q6_emotion_vs_action = df_master \
#    .filter(F.col("AIDRConfidence") > MIN_CONFIDENCE) \
#    .groupBy("event_date", "AIDRLabel") \
#    .count() \
#    .orderBy("event_date")

print("Calcolo Query 7 (Matrice Giorno-Ora)...")

# Raggruppiamo per Giorno E Ora
q7_heatmap_data = df_master \
    .groupBy("event_date", "hour") \
    .count() \
    .withColumnRenamed("count", "intensity") \
    .orderBy("event_date", "hour")

print("Calcolo Query 8 (Top Viral Tweets)...")

# Cerchiamo i messaggi identici ripetuti più volte (segno di RT massiccio)
# Filtriamo per categorie "utili" per evitare che vinca "Hello" o spam
target_labels = ["caution_and_advice", "infrastructure_and_utilities_damage", "donation_and_volunteering"]

q8_viral_messages = df_final \
    .filter(F.col("AIDRLabel").isin(target_labels)) \
    .groupBy("tweet_text", "AIDRLabel", "emotion") \
    .count() \
    .withColumnRenamed("count", "retweet_count") \
    .orderBy(F.desc("retweet_count")) \
    .limit(20) # Prendiamo solo i top 50 messaggi virali

print("Dati per Analisi Geospaziale...")

# Usiamo df_final che ora ha anche le emozioni e i follower (se aggiunti sopra)
geo_df = df_final.select(
    "event_date",
    "latitude",
    "longitude",
    "followers",     # Ora disponibile grazie alla modifica su df_cleaned
    "emotion",       # L'emozione calcolata dalla GPU!
    "AIDRLabel"      # Utile per colorare la mappa per categoria
).filter(
    F.col("latitude").isNotNull() & F.col("longitude").isNotNull()
).orderBy("event_date")


# Raggruppiamo sia per DATA che per EMOZIONE
q_emotion_daily = df_final.groupBy("event_date", "emotion").agg(
    # 1. Totale Tweet per quella emozione in quel giorno
    F.count("*").alias("total_count"),

    # 2. Tweet Normali (Originali)
    F.sum(F.when(F.col("is_retweet") == False, 1).otherwise(0)).alias("original_count"),

    # 3. Retweet (Viralità)
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date", F.desc("total_count")) # Ordiniamo per data, e poi per l'emozione più frequente

# Mostriamo il risultato
geo_df.show()


# ==========================================
# SALVATAGGIO CSV
# ==========================================
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

#Salvataggio CSV
#TODO mettere tutti i dataframe in un array e generalizzare
print("Salvataggio file CSV...")

pdf_q1 = q1_daily_trend.toPandas()
pdf_q1.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q1.to_csv(f"{output_dir}/q1_trend_giornaliero.csv", index=False)

pdf_q2 = q2_hourly_zoom.toPandas()
pdf_q2.to_csv(f"{output_dir}/q2_zoom_orario.csv", index=False)

pdf_q3 = q3_category_dist.toPandas()
pdf_q3.to_csv(f"{output_dir}/q3_categorie.csv", index=False)

#pdf_q4 = q4_critical_locations.toPandas()
#pdf_q4.to_csv(f"{output_dir}/q4_luoghi_critici.csv", index=False)

pdf_q5 = q5_damage_over_time.toPandas()
pdf_q5.to_csv(f"{output_dir}/q5_danni_tempo.csv", index=False)

# Q5
 #pdf_q6 = q6_emotion_vs_action.toPandas()
# Pivot table con Pandas per avere le date sulle righe e le categorie come colonne
# Questo rende facilissimo fare il grafico su Streamlit
#pdf_q6_pivot = pdf_q6.pivot(index='event_date', columns='AIDRLabel', values='count').fillna(0).reset_index()
#pdf_q6_pivot.rename(columns={'event_date': 'date'}, inplace=True)
#pdf_q6_pivot.to_csv(f"{output_dir}/q6_emotion_vs_action.csv", index=False)

# Q6
pdf_q7 = q7_heatmap_data.toPandas()
pdf_q7.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q7.to_csv(f"{output_dir}/q7_heatmap.csv", index=False)

# Q7
pdf_q8 = q8_viral_messages.toPandas()
pdf_q8.to_csv(f"{output_dir}/q8_viral_tweets.csv", index=False)

pdf_qgeo = geo_df.toPandas()
pdf_qgeo.to_csv(f"{output_dir}/qgeo.csv", index=False)



q_emotion_daily.toPandas().to_csv(f"{output_dir}/q_emotion_stats.csv", index=False)
print("Salvataggio statistiche emozioni completato.")

print(f"Tutto fatto! I file sono in: {output_dir}")
#Chiusura Spark
spark.stop()