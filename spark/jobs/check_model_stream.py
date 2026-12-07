"""Check that the saved PipelineModel works on a streaming DataFrame.

Run:
    docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/check_model_stream.py

Writes a few 2023 flights as JSON files, reads them back with readStream,
applies the model and prints the predictions. Also checks that the stream
gives the same probabilities as a batch transform of the same rows.
"""
import shutil
import tempfile

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

MODEL_DIR = "/models/flight_delay_model"
DATA = "/data/processed/flights_1m.csv"

SCHEMA = StructType([
    StructField("FL_DATE", StringType()),
    StructField("AIRLINE_CODE", StringType()),
    StructField("ORIGIN", StringType()),
    StructField("DEST", StringType()),
    StructField("CRS_DEP_TIME", DoubleType()),
    StructField("CRS_ARR_TIME", DoubleType()),
    StructField("DISTANCE", DoubleType()),
    StructField("CRS_ELAPSED_TIME", DoubleType()),
])

spark = SparkSession.builder.appName("check-model-stream").getOrCreate()
spark.sparkContext.setLogLevel("WARN")
model = PipelineModel.load(MODEL_DIR)

rows = (spark.read.option("header", True).csv(DATA)
        .filter(F.col("FL_DATE") >= "2023-08-01")
        .select([F.col(f.name).cast(f.dataType).alias(f.name) for f in SCHEMA.fields])
        .limit(200))
# include an airport/route the model has never seen, to test unseen categories
unseen = spark.createDataFrame([("2023-08-15", "ZZ", "XXX", "YYY", 900.0, 1100.0, 500.0, 120.0)], SCHEMA)
rows = rows.unionByName(unseen)

src = tempfile.mkdtemp(prefix="stream_in_")
rows.coalesce(1).write.mode("overwrite").json(src)

stream = spark.readStream.schema(SCHEMA).json(src)
pred = model.transform(stream).select(
    "FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "CRS_DEP_TIME",
    F.round("ROUTE_delay_rate", 3).alias("route_rate"),
    vector_to_array("probability")[1].alias("p"), "prediction")
q = pred.writeStream.format("memory").queryName("preds").outputMode("append").start()
q.processAllAvailable()
q.stop()

out = spark.table("preds")
n = out.count()
print(f"stream rows predicted: {n} (expected {rows.count()})")
out.orderBy(F.desc("p")).withColumn("p", F.round("p", 3)).show(5, truncate=False)
out.filter(F.col("ORIGIN") == "XXX").withColumn("p", F.round("p", 3)).show(truncate=False)

batch = model.transform(rows).select("FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "CRS_DEP_TIME",
                                     vector_to_array("probability")[1].alias("p_batch"))
diff = (out.join(batch, ["FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "CRS_DEP_TIME"])
           .agg(F.max(F.abs(F.col("p") - F.col("p_batch")))).first()[0])
print(f"max |stream - batch| probability difference: {diff}")
print("STREAM CHECK OK" if n == rows.count() and diff is not None and diff < 1e-9 else "STREAM CHECK FAILED")

shutil.rmtree(src, ignore_errors=True)
spark.stop()
