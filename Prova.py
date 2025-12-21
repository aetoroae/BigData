import os
import sys
import time

# --- 1. CONFIGURAZIONE FORZATA ---
os.environ['PYSPARK_SUBMIT_ARGS'] = '--driver-memory 8g pyspark-shell'
os.environ['HADOOP_HOME'] = "C:\\hadoop"
if "C:\\hadoop\\bin" not in os.environ['PATH']:
    sys.path.append("C:\\hadoop\\bin")
    os.environ['PATH'] += ";C:\\hadoop\\bin"

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

print("--- INIZIO STRESS TEST ---")
spark = SparkSession.builder.appName("MemoryHog").getOrCreate()

# Conferma che il LIMITE è 8GB
max_mem = spark.sparkContext._jvm.java.lang.Runtime.getRuntime().maxMemory() / (1024**3)
print(f"1. LIMITE AUTORIZZATO (Tetto Massimo): {max_mem:.2f} GB")

print("\n2. Sto creando un DataFrame GIGANTE per riempire la RAM...")
print("   (Questo processo impiegherà circa 30-60 secondi)")

# Creiamo 5 Milioni di righe, ognuna contenente una stringa pesante (1KB)
# 5.000.000 * 1KB = ~5 GB di dati grezzi + overhead Java
df = spark.range(0, 5_000_000).withColumn("zavorra", F.lit("A" * 1024))

# .cache() dice a Spark: "Tieni tutto in RAM, non cancellare nulla!"
df.cache()

# L'azione .count() obbliga Spark a calcolare e mettere in memoria
count = df.count()

print(f"\n3. FATTO! Ho caricato {count} righe pesanti.")
print("   ORA GUARDA IL TASK MANAGER!")
print("   Il processo Java dovrebbe occupare circa 4-6 GB.")
print("   Ti lascio 60 secondi per guardare prima di chiudere...")

time.sleep(60) # Pausa per darti tempo di guardare
spark.stop()