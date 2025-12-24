#Librerie di sistema
import os
import sys

# Configurazione ambiente Hadoop per Windows, da disattivare su Linux o Macos
os.environ['PYSPARK_SUBMIT_ARGS'] = '--driver-memory 8g pyspark-shell'
os.environ['HADOOP_HOME'] = "C:\\hadoop"
sys.path.append("C:\\hadoop\\bin")
curr_path = os.environ.get('PATH')
os.environ['PATH'] = f"C:\\hadoop\\bin;{curr_path}"

#Librerie
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import TimestampType, StructField, StructType, StringType, FloatType
import pandas as pd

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
    #Se presente il testo esteso lo prendo, altrimenti prendo l'altro
    "tweet_text",
    F.coalesce(F.col("extended_tweet.full_text"), F.col("text"))
).withColumn(
    "created_at_ts",
    #Si considera il fuso orario del texas, visto che i dati base utilizzano UTC+0
    F.from_utc_timestamp(
        F.to_timestamp(F.col("created_at"), "EEE MMM dd HH:mm:ss ZZZZ yyyy"),
        "America/Chicago"
    )
).select(
    F.col("id_str").alias("json_id"),
    #Colonna con l'orario del Texas (UTC-5)
    F.col("created_at_ts"),

    #Data
    F.to_date(F.col("created_at_ts")).alias("event_date"),

    #Ora
    F.hour(F.col("created_at_ts")).alias("hour"),

    F.when(F.col("retweeted_status").isNotNull(), True).otherwise(False).alias("is_retweet"),
    F.col("tweet_text"),
    #Luogo
    F.col("place.full_name").alias("place_name"),
    #Coordinate geografiche
    F.col("coordinates.coordinates")[1].alias("latitude"),
    F.col("coordinates.coordinates")[0].alias("longitude")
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

q4_critical_locations = df_master \
    .filter(F.col("place_name").isNotNull()) \
    .filter(F.col("AIDRLabel").isin(critical_labels)) \
    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE) \
    .groupBy("place_name", "AIDRLabel") \
    .count() \
    .orderBy(F.desc("count")) \
    .limit(100)

print("Calcolo Query 5 (Danni nel tempo)")
q5_damage_over_time = df_master \
    .filter(F.col("AIDRLabel") == "infrastructure_and_utilities_damage") \
    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE)\
    .groupBy("event_date") \
    .count() \
    .orderBy("event_date")

print("Calcolo Query 6 (Empatia vs Danni)...")
q6_emotion_vs_action = df_master \
    .filter(F.col("AIDRConfidence") > MIN_CONFIDENCE) \
    .groupBy("event_date", "AIDRLabel") \
    .count() \
    .orderBy("event_date")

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

q8_viral_messages = df_master \
    .filter(F.col("AIDRLabel").isin(target_labels)) \
    .groupBy("tweet_text", "AIDRLabel") \
    .count() \
    .withColumnRenamed("count", "retweet_count") \
    .orderBy(F.desc("retweet_count")) \
    .limit(20) # Prendiamo solo i top 50 messaggi virali

print("Dati per")
# Creiamo il DataFrame selezionando solo i campi necessari
geo_df = df.select(
    # Estraiamo la data dal timestamp
    F.to_date(F.to_timestamp(F.col("created_at"), "EEE MMM dd HH:mm:ss ZZZZ yyyy")).alias("event_date"),

    # Estraiamo le coordinate (Ricorda: array GeoJSON è [Longitudine, Latitudine])
    F.col("coordinates.coordinates")[1].alias("latitude"),
    F.col("coordinates.coordinates")[0].alias("longitude"),

    # Numero di follower dell'utente
    F.col("user.followers_count").alias("followers")
).filter(
    #Filtriamo dove le coordinate NON sono null
    F.col("latitude").isNotNull() & F.col("longitude").isNotNull()
).orderBy("event_date")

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

pdf_q4 = q4_critical_locations.toPandas()
pdf_q4.to_csv(f"{output_dir}/q4_luoghi_critici.csv", index=False)

pdf_q5 = q5_damage_over_time.toPandas()
pdf_q5.to_csv(f"{output_dir}/q5_danni_tempo.csv", index=False)

# Q5
pdf_q6 = q6_emotion_vs_action.toPandas()
# Pivot table con Pandas per avere le date sulle righe e le categorie come colonne
# Questo rende facilissimo fare il grafico su Streamlit
pdf_q6_pivot = pdf_q6.pivot(index='event_date', columns='AIDRLabel', values='count').fillna(0).reset_index()
pdf_q6_pivot.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q6_pivot.to_csv(f"{output_dir}/q6_emotion_vs_action.csv", index=False)

# Q6
pdf_q7 = q7_heatmap_data.toPandas()
pdf_q7.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q7.to_csv(f"{output_dir}/q7_heatmap.csv", index=False)

# Q7
pdf_q8 = q8_viral_messages.toPandas()
pdf_q8.to_csv(f"{output_dir}/q8_viral_tweets.csv", index=False)

pdf_qgeo = geo_df.toPandas()
pdf_qgeo.to_csv(f"{output_dir}/qgeo.csv", index=False)

print(f"Tutto fatto! I file sono in: {output_dir}")
#Chiusura Spark
spark.stop()