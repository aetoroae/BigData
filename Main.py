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
from pyspark.sql.types import StructField, StructType, StringType, FloatType
from pyspark.sql.functions import pandas_udf
import pandas as pd
import torch

#Verifico l'utilizzo della GPU, nel mio caso una GTX 1060 da 6GB per velocizzare la classificazione
print(f"GPU Disponibile: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Nome GPU: {torch.cuda.get_device_name(0)}")

#Funzione che classifica i messaggi tweet mediante
@pandas_udf(StringType())
def classify_emotion_gpu(texts: pd.Series) -> pd.Series:
    from transformers import pipeline

    #Serve ad utilizzare la GPU se disponibile
    device = 0 if torch.cuda.is_available() else -1

    #Si costruisce la pipeline
    classifier = pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=1,
        truncation=True,
        batch_size=128,
        device=device
    )

    #Inferenza
    predictions = classifier(texts.tolist())

    #Estrazione label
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
output_dir = "C:/Users/Cristian Trofusha/Desktop/Bigdata/Risultati"

MIN_CONFIDENCE = 0

df = spark.read.json(path_input_json)

#Pulizia dei dati
df_cleaned = df.withColumn(
    "tweet_text",
    F.coalesce(
        #Retweet lungo
        F.col("retweeted_status.extended_tweet.full_text"),

        #Retweet corto
        F.col("retweeted_status.text"),

        #Retweet lungo
        F.col("extended_tweet.full_text"),

        #Retweet corto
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
    F.col("user.followers_count").alias("followers"),
    F.col("user.screen_name").alias("nickname")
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

#Eseguo la join tra le tabelle
#drop(df_labels.Date) elimina la colonna 'Date' del CSV per sicurezza dopo l'unione per evitare conflitti tra le date
df_master = df_cleaned.join(
    df_labels,
    F.col("json_id") == F.col("TweetID"),
    "inner"
).drop(df_labels.Date)


#Pulizia dati ulteriore per diminuire i tweet da classificare, considerando solo quelli senza rumore
df_relevant_subset = df_master.filter(
    (F.col("AIDRConfidence") >= MIN_CONFIDENCE) &
    (F.col("AIDRLabel") != "not_related_or_irrelevant") &
    (F.col("AIDRLabel").isNotNull())
)

#Questo serve per non calcolare più volte la predizione tramite LLM, tra l'altro essi funzionano in maniera
#non esattamente deterministica visto l'alto grado di parallelizzazione ed altri fattori
df_unique_texts = df_relevant_subset.select("tweet_text").distinct()

#Ripartizione dei testi unici da dare in pasto alla GPU, solo 2 cosi non esplode tutto
df_unique_repart = df_unique_texts.coalesce(2)

#Ora avviene la classificazione, con la mia GTX 1060 ci mette 10 minuti circa
df_unique_classified = df_unique_repart.withColumn(
    "emotion",
    classify_emotion_gpu(F.col("tweet_text"))
)

#Propago le etichette costuite
df_master_emotions = df_relevant_subset.join(
    df_unique_classified,
    on="tweet_text",
    how="left"
)

#Ora mantengo questo dataframe in contemporanea con quello completo per facilitarmi le query
#Si potrebbe riunire mettendo dove non si è classificato semplicemente null, ma mi secca

#Ora inserisco entrambi i dataframe in cache
df_final = df_master_emotions.cache()
df_master.cache()

#Esecuzione delle query

#Query per contare i numeri di tweet/retweet/ tweet totali per giorno
q1_daily_trend = (df_master.groupBy("event_date")
    .agg(
    #Conteggio totale tweet
    F.count("*").alias("count"),

    #Conteggio retweet e originali
    #Somma 1 se la colonna 'is_retweet' è True, altrimenti 0
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date"))

#Stessa query ma che non conta quelli non rilevanti
q11_daily_trend = (df_final.groupBy("event_date")
    .agg(
    #Conteggio totale tweet
    F.count("*").alias("count"),

    #Conteggio retweet e originali
    #Somma 1 se la colonna 'is_retweet' è True, altrimenti 0
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date"))

#Query per contare i tweet di ogni AIDRcategory che supera la soglia, ciò si potrebbe fare anche da frontend
#visto che i dati sono pochi, ma questa certamente ottimizza facendola una volta sola
q3_category_dist = df_master \
    .filter(F.col("AIDRConfidence") >= MIN_CONFIDENCE) \
    .groupBy("AIDRLabel") \
    .agg(
    #Totale complessivo
    F.count("*").alias("total_tweets"),

    #Conteggio dei soli retweet
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count"),

    #Conteggio dei soli originali
    F.sum(F.when(F.col("is_retweet") == False, 1).otherwise(0)).alias("original_count")
) \
    .orderBy(F.desc("total_tweets"))

#Definiamo le categorie "pericolose" basate sulla tassonomia del paper
critical_labels = ["injured_or_dead_people", "infrastructure_and_utilities_damage"]
q4_critical_locations = df_final \
    .filter(F.col("place_name").isNotNull()) \
    .filter(F.col("AIDRLabel").isin(critical_labels)) \
    .groupBy("place_name") \
    .agg(
        F.count("*").alias("count")
    ) \
    .orderBy(F.desc("count")) \
    .limit(5)

    #Query che somma i Tweet per ora e giorno considerando il fuso orario americano
q7_heatmap_data = df_final \
    .groupBy("event_date", "hour") \
    .count() \
    .withColumnRenamed("count", "intensity") \
    .orderBy("event_date", "hour")

#Query per trovare i 20 messaggi più virali dell'emergenza considerando
q8_viral_messages = df_final \
    .groupBy("tweet_text", "AIDRLabel", "emotion") \
    .count() \
    .withColumnRenamed("count", "retweet_count") \
    .orderBy(F.desc("retweet_count")) \
    .limit(20)

#Query necessaria per visualizzare i dati su una mappa, purtroppo la maggior parte delle posizioni è spenta
geo_df = df_final.select(
    "event_date",
    "latitude",
    "longitude",
    "tweet_text",
    "followers",
    "emotion",
    "AIDRLabel",
    "is_retweet",
    "nickname"
).filter(
    F.col("latitude").isNotNull() & F.col("longitude").isNotNull() #Scarto quelli senza informazioni sulla posizione
).orderBy("event_date")

#Query necessaria ad avere il conteggio delle emozioni per giorno, riuscendo a scindere tweet originali da retweet
q_emotion_daily = df_final.groupBy("event_date", "emotion").agg(
    #Totale
    F.count("*").alias("total_count"),

    #Tweet originali
    F.sum(F.when(F.col("is_retweet") == False, 1).otherwise(0)).alias("original_count"),

    #Retweet
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date", F.desc("total_count"))

#Query che fa la stessa cosa di prima ma per AIDRLabel, non sto a generalizzare inserendo funzioni perchè
#Non è lo scopo del progetto
q_category_daily = df_final.groupBy("event_date", "AIDRLabel").agg(
    #Totale
    F.count("*").alias("total_count"),

    #Tweet originali
    F.sum(F.when(F.col("is_retweet") == False, 1).otherwise(0)).alias("original_count"),

    #Retweet
    F.sum(F.when(F.col("is_retweet") == True, 1).otherwise(0)).alias("retweet_count")
).orderBy("event_date", F.desc("total_count")) # Ordiniamo per data, e poi per l'emozione più frequente


#Salvataggio CSV

#Creo la sottocartella nel caso in cui non ci fosse
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

#Salvataggio CSV
pdf_q1 = q1_daily_trend.toPandas()
pdf_q1.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q1.to_csv(f"{output_dir}/q1_trend_giornaliero.csv", index=False)

pdf_q11 = q11_daily_trend.toPandas()
pdf_q11.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q11.to_csv(f"{output_dir}/q11_trend_giornaliero.csv", index=False)

pdf_q7 = q7_heatmap_data.toPandas()
pdf_q7.rename(columns={'event_date': 'date'}, inplace=True)
pdf_q7.to_csv(f"{output_dir}/q7_heatmap.csv", index=False)

q8_viral_messages.toPandas().to_csv(f"{output_dir}/q8_viral_tweets.csv", index=False)
geo_df.toPandas().to_csv(f"{output_dir}/qgeo.csv", index=False)
q_emotion_daily.toPandas().to_csv(f"{output_dir}/q_emotion_stats.csv", index=False)
q_category_daily.toPandas().to_csv(f"{output_dir}/q_category_stats.csv", index=False)
q3_category_dist.toPandas().to_csv(f"{output_dir}/q3_categorie.csv", index=False)
q4_critical_locations.toPandas().to_csv(f"{output_dir}/q4_critical.csv", index=False)

#Chiusura Spark
spark.stop()