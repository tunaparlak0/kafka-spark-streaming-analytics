"""Connectivity check: Spark -> Kafka -> Spark -> PostgreSQL.

Run:
    docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/smoke_test.py
"""
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType

BOOTSTRAP = os.environ["KAFKA_BOOTSTRAP"]
TOPIC = "smoke-test"
PG_URL = os.environ["PG_URL"]
PG_PROPS = {"user": os.environ["PG_USER"], "password": os.environ["PG_PASSWORD"],
            "driver": "org.postgresql.Driver"}

spark = SparkSession.builder.appName("smoke-test").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# 1) write a few JSON messages to Kafka
rows = [("AA", "JFK", 1), ("DL", "ATL", 2), ("UA", "ORD", 3)]
df = spark.createDataFrame(rows, ["airline", "origin", "n"])
(df.select(F.to_json(F.struct("*")).alias("value"))
   .write.format("kafka")
   .option("kafka.bootstrap.servers", BOOTSTRAP)
   .option("topic", TOPIC)
   .save())
print(f"[1/3] wrote {df.count()} messages to Kafka topic '{TOPIC}'")

# 2) read them back from Kafka and parse the JSON
schema = StructType([StructField("airline", StringType()),
                     StructField("origin", StringType()),
                     StructField("n", IntegerType())])
back = (spark.read.format("kafka")
        .option("kafka.bootstrap.servers", BOOTSTRAP)
        .option("subscribe", TOPIC)
        .option("startingOffsets", "earliest")
        .load()
        .select(F.from_json(F.col("value").cast("string"), schema).alias("j"))
        .select("j.*"))
print(f"[2/3] read {back.count()} messages back from Kafka")
back.show()

# 3) write to PostgreSQL and read back
back.write.jdbc(PG_URL, "smoke_test", mode="overwrite", properties=PG_PROPS)
n = spark.read.jdbc(PG_URL, "smoke_test", properties=PG_PROPS).count()
print(f"[3/3] PostgreSQL table 'smoke_test' has {n} rows")

print("SMOKE TEST OK")
spark.stop()
