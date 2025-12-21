# Librerie e configurazione
import os
import sys

# Configurazione ambiente Hadoop per Windows
os.environ['PYSPARK_SUBMIT_ARGS'] = '--driver-memory 8g pyspark-shell'
os.environ['HADOOP_HOME'] = "C:\\hadoop"
sys.path.append("C:\\hadoop\\bin")
curr_path = os.environ.get('PATH')
os.environ['PATH'] = f"C:\\hadoop\\bin;{curr_path}"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import TimestampType, StructField, StructType, StringType, FloatType
import pandas as pd

# Creazione contesto spark
spark = SparkSession.builder \
    .appName("DisasterTweetsIngestion") \
    .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
    .getOrCreate()

# PATH DATI (Verifica che siano corretti sul tuo PC)
path_input_json = "C:/Users/Cristian Trofusha/Desktop/Bigdata/DisastriNaturali/*.gz"
path_input_csv = "C:/Users/Cristian Trofusha/Desktop/Bigdata/DisastriNaturali/harvey_data_2017_aidr_classification.txt"
output_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata"

print("--- 1. LETTURA JSON (Contenuto e Luoghi) ---")
df = spark.read.json(path_input_json)

# Fase 0: Pulizia JSON
df_cleaned = df.withColumn(
    "tweet_text",
    F.coalesce(F.col("extended_tweet.full_text"), F.col("text"))
).withColumn(
    "created_at_ts",
    F.to_timestamp(F.col("created_at"), "EEE MMM dd HH:mm:ss ZZZZ yyyy")
).select(
    F.col("id_str").alias("json_id"),
    F.col("created_at_ts"),
    # MODIFICA IMPORTANTE: Chiamiamo questa colonna 'event_date' per non confonderla con 'Date' del CSV
    F.to_date(F.col("created_at_ts")).alias("event_date"),
    F.hour(F.col("created_at_ts")).alias("hour"),
    F.col("tweet_text"),
    F.col("place.full_name").alias("place_name")
)

print("--- 2. LETTURA CSV (Etichette AIDR) ---")
csv_schema = StructType([
    StructField("TweetID", StringType(), True),
    StructField("Date", StringType(), True),  # Questa colonna 'Date' creava il conflitto!
    StructField("AIDRLabel", StringType(), True),
    StructField("AIDRConfidence", FloatType(), True)
])

df_labels = spark.read \
    .option("header", "true") \
    .option("sep", "\t") \
    .schema(csv_schema) \
    .csv(path_input_csv)

# Nota: Non ci serve ricalcolare la data qui perché useremo 'event_date' dal JSON

print("--- 3. JOIN (Unione JSON + CSV) ---")
# Eseguiamo la join.
# drop(df_labels.Date) elimina la colonna 'Date' del CSV per sicurezza dopo l'unione
df_master = df_cleaned.join(
    df_labels,
    F.col("json_id") == F.col("TweetID"),
    "inner"
).drop(df_labels.Date)

# Cache per velocizzare
df_master.cache()
print(f"Join completata. Tweet totali processati: {df_master.count()}")

# ==========================================
# ESECUZIONE QUERY (Tutte aggiornate con event_date)
# ==========================================

print("Calcolo Query 1 (Trend Giornaliero)...")
# Usiamo 'event_date' invece di 'date'
q1_daily_trend = df_master.groupBy("event_date") \
    .count() \
    .orderBy("event_date")

print("Calcolo Query 2 (Zoom Orario sul picco)...")
if q1_daily_trend.count() > 0:
    peak_date_row = q1_daily_trend.orderBy(F.desc("count")).first()
    # Usiamo 'event_date'
    peak_date = peak_date_row["event_date"]

    # Filtriamo su 'event_date'
    q2_hourly_zoom = df_master.filter(F.col("event_date") == peak_date) \
        .groupBy("hour") \
        .count() \
        .orderBy("hour")
else:
    q2_hourly_zoom = spark.createDataFrame([], schema=StructType(
        [StructField("hour", StringType()), StructField("count", StringType())]))

print("Calcolo Query 3 (Distribuzione Categorie)...")
q3_category_dist = df_master \
    .groupBy("AIDRLabel") \
    .count() \
    .withColumnRenamed("count", "total_tweets") \
    .orderBy(F.desc("total_tweets"))

print("Calcolo Query 4 (Luoghi Critici)...")
critical_labels = ["injured_or_dead_people", "infrastructure_and_utilities_damage"]

q4_critical_locations = df_master \
    .filter(F.col("place_name").isNotNull()) \
    .filter(F.col("AIDRLabel").isin(critical_labels)) \
    .groupBy("place_name", "AIDRLabel") \
    .count() \
    .orderBy(F.desc("count")) \
    .limit(100)

# ==========================================
# SALVATAGGIO CSV
# ==========================================
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("Salvataggio file CSV...")

pdf_q1 = q1_daily_trend.toPandas()
# Rinominiamo la colonna nel CSV per chiarezza
pdf_q1.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q1.to_csv(f"{output_dir}/q1_trend_giornaliero.csv", index=False)

pdf_q2 = q2_hourly_zoom.toPandas()
pdf_q2.to_csv(f"{output_dir}/q2_zoom_orario.csv", index=False)

pdf_q3 = q3_category_dist.toPandas()
pdf_q3.to_csv(f"{output_dir}/q3_categorie.csv", index=False)

pdf_q4 = q4_critical_locations.toPandas()
pdf_q4.to_csv(f"{output_dir}/q4_luoghi_critici.csv", index=False)

print(f"Tutto fatto! I file sono in: {output_dir}")

spark.stop()