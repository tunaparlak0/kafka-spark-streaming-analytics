"""Check the live predictions against a batch run of the same model.

Run (while or after the system streams):
    docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/verify_stream.py

Reads the flights the streaming job has stored in PostgreSQL, finds the same
flights in the CSV by their SEQ (row number, as sent by the producer), computes
their live airport features in one batch run over the streamed period, predicts
them again with a plain batch transform of the saved model and compares:
  * every streamed live feature, probability and prediction with the batch result,
  * the live evaluation metrics with the batch metrics on the same flights.
Once the whole of 2023 has been replayed the streamed flights are the complete
test set, so the metrics must also equal docs/results/model_metrics.json.
"""
import json
import os
from functools import reduce
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from features import LIVE_FEATURES, add_live_features, read_flights_with_seq

DATA = "/data/processed/flights_1m.csv"
MODEL_DIR = os.environ.get("MODEL_DIR", "/models/flight_delay_model")
METRICS = Path("/docs/results/model_metrics.json")
PG_URL = os.environ["PG_URL"]
PG_PROPS = {"user": os.environ["PG_USER"], "password": os.environ["PG_PASSWORD"],
            "driver": "org.postgresql.Driver"}
DELAY_THRESHOLD_MIN = 15
NUMERIC = ["CRS_DEP_TIME", "CRS_ARR_TIME", "DISTANCE", "CRS_ELAPSED_TIME",
           "DEP_DELAY", "ARR_DELAY", "CANCELLED", "DIVERTED"]

spark = SparkSession.builder.appName("verify-stream").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

live = (spark.read.jdbc(PG_URL, "predictions", properties=PG_PROPS)
        .select(F.col("seq").alias("SEQ"), F.col("p_delay").alias("p_live"), F.col("prediction").alias("pred_live"),
                F.col("actual_delayed").alias("actual_live"),
                *[F.col(c.lower()).alias(f"{c}_live") for c in LIVE_FEATURES])
        .cache())   # one snapshot: the table keeps growing while the stream runs
n_live = live.count()
if n_live == 0:
    raise SystemExit("no predictions stored yet")

# SEQ = data row number in the CSV (1-based), exactly as the producer counts it. The stream's
# history starts with the first flight it received, so the batch run counts departures from
# that flight on (the CSV is sorted by time, and later flights never count for earlier ones).
first_seq = live.agg(F.min("SEQ")).first()[0]
streamed = (read_flights_with_seq(spark, DATA)
            .select("SEQ", "FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST",
                    *[F.col(c).cast("double").alias(c) for c in NUMERIC])
            .filter(F.col("SEQ") >= first_seq))
flights = add_live_features(streamed, streamed).join(live, "SEQ")

arrived = (F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0) & F.col("ARR_DELAY").isNotNull()
both = (PipelineModel.load(MODEL_DIR).transform(flights)
        .select("SEQ", "p_live", "pred_live", "actual_live",
                *LIVE_FEATURES, *[f"{c}_live" for c in LIVE_FEATURES],
                vector_to_array("probability")[1].alias("p_batch"),
                F.col("prediction").cast("int").alias("pred_batch"),
                F.when(arrived, (F.col("ARR_DELAY") > DELAY_THRESHOLD_MIN).cast("int")).alias("label"))
        .cache())

s = both.agg(F.count("*").alias("n"),
             F.sum((F.col("pred_live") != F.col("pred_batch")).cast("int")).alias("pred_diff"),
             F.max(F.abs(F.col("p_live") - F.col("p_batch"))).alias("max_p_diff"),
             F.sum(reduce(lambda a, b: a | b, [~F.col(f"{c}_live").eqNullSafe(F.col(c)) for c in LIVE_FEATURES])
                   .cast("int")).alias("feature_diff"),
             F.sum((~F.col("actual_live").eqNullSafe(F.col("label"))).cast("int")).alias("label_diff")).first()


def metrics(pred_col: str) -> dict:
    r = (both.filter(F.col("label").isNotNull())
         .agg(F.count("*").alias("n"),
              F.sum(((F.col(pred_col) == 1) & (F.col("label") == 1)).cast("int")).alias("tp"),
              F.sum(F.col(pred_col)).alias("pp"), F.sum("label").alias("ap"),
              F.avg((F.col(pred_col) == F.col("label")).cast("double")).alias("acc")).first())
    return {"flights": r["n"], "precision": round(r["tp"] / r["pp"], 4), "recall": round(r["tp"] / r["ap"], 4),
            "f1": round(2 * r["tp"] / (r["pp"] + r["ap"]), 4), "accuracy": round(r["acc"], 4)}


m_live, m_batch = metrics("pred_live"), metrics("pred_batch")
print(f"streamed flights stored: {n_live:,}; matched in the CSV by SEQ: {s['n']:,}")
print(f"predictions that differ from the batch run: {s['pred_diff']}")
print(f"flights whose live features differ from the batch run: {s['feature_diff']}")
print(f"largest probability difference: {s['max_p_diff']}")
print(f"actual outcomes that differ from the CSV: {s['label_diff']}")
print(f"live  metrics: {m_live}")
print(f"batch metrics: {m_batch}")
ok = (s["n"] == n_live and s["pred_diff"] == 0 and s["feature_diff"] == 0 and s["max_p_diff"] < 1e-9
      and s["label_diff"] == 0)
test = json.loads(METRICS.read_text())["test_2023"] if METRICS.exists() else None
if test and m_live["flights"] == test["rows"]:
    same = all(abs(m_live[k] - test[k]) < 1e-3 for k in ["precision", "recall", "f1", "accuracy"])
    print(f"whole 2023 test set streamed; offline test metrics: precision {test['precision']}, "
          f"recall {test['recall']}, f1 {test['f1']}, accuracy {test['accuracy']} -> "
          f"{'equal' if same else 'DIFFERENT'}")
    ok = ok and same
else:
    print("replay not finished yet: live metrics cover only part of 2023")
print("VERIFY OK" if ok else "VERIFY FAILED")
spark.stop()
