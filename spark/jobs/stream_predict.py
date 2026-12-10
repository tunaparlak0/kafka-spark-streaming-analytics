"""Real-time flight-delay prediction: Kafka -> Spark Structured Streaming -> MLlib -> PostgreSQL.

Run (started automatically by docker compose as the `streaming` service):
    /opt/spark/bin/spark-submit /app/jobs/stream_predict.py

Every micro-batch (default: every 10 seconds):
  1. reads the new flight messages (JSON) from the Kafka topic,
  2. parses them into typed columns,
  3. computes the live airport features (features.py): how many flights left the
     origin airport in the last 3 h / 24 h before the prediction time and how
     late they were. The departures come from the flights of this batch and of
     the earlier batches, read back from PostgreSQL (the last HISTORY_DAYS days),
  4. applies the saved PipelineModel, which runs the same pre-processing as in
     training (date/time features, imputation, indexing, delay rates) and the
     classifier,
  5. appends the predictions to the PostgreSQL table `predictions` and one row
     with timing information to `batch_metrics`; the dashboard reads both.

The messages also carry the actual outcome of each flight (DEP_DELAY, ARR_DELAY,
CANCELLED, DIVERTED). A flight's own outcome is never an input of its own
prediction: ARR_DELAY is only stored for the live evaluation, and DEP_DELAY only
counts for later flights, once the departure has happened (see features.py).

Output is exactly-once: Spark replays a failed micro-batch with the same batch
id, and the batch's old rows are deleted before it is written again.
"""
import os
import time
from datetime import datetime, timedelta, timezone

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType, StructField,
                               StructType, TimestampType)

from features import EVENT_COLUMNS, HISTORY_DAYS, LIVE_FEATURES, add_live_features

BOOTSTRAP = os.environ["KAFKA_BOOTSTRAP"]
TOPIC = os.environ.get("KAFKA_TOPIC", "flights")
PG_URL = os.environ["PG_URL"]
PG_USER, PG_PASSWORD = os.environ["PG_USER"], os.environ["PG_PASSWORD"]
PG_PROPS = {"user": PG_USER, "password": PG_PASSWORD, "driver": "org.postgresql.Driver"}
MODEL_DIR = os.environ.get("MODEL_DIR", "/models/flight_delay_model")
CHECKPOINT = os.environ.get("CHECKPOINT_DIR", "/data/output/checkpoints/predictions")
TRIGGER = os.environ.get("TRIGGER_INTERVAL", "10 seconds")
MAX_OFFSETS = int(os.environ.get("MAX_OFFSETS_PER_TRIGGER", "2000"))
SHOW_ROWS = int(os.environ.get("SHOW_ROWS", "5"))
DELAY_THRESHOLD_MIN = 15  # same label definition as in train_model.py

# JSON message written by producer/producer.py
SCHEMA = StructType([
    StructField("SEQ", LongType()),            # row number in the CSV, unique per flight
    StructField("FL_DATE", StringType()),
    StructField("AIRLINE", StringType()),
    StructField("AIRLINE_CODE", StringType()),
    StructField("FL_NUMBER", IntegerType()),
    StructField("ORIGIN", StringType()),
    StructField("ORIGIN_CITY", StringType()),
    StructField("DEST", StringType()),
    StructField("DEST_CITY", StringType()),
    StructField("CRS_DEP_TIME", DoubleType()),
    StructField("CRS_ARR_TIME", DoubleType()),
    StructField("CRS_ELAPSED_TIME", DoubleType()),
    StructField("DISTANCE", DoubleType()),
    # actual outcome: never an input of the flight's own prediction
    StructField("DEP_DELAY", DoubleType()),
    StructField("ARR_DELAY", DoubleType()),
    StructField("CANCELLED", DoubleType()),
    StructField("DIVERTED", DoubleType()),
])

DDL = [
    """CREATE TABLE IF NOT EXISTS predictions (
           id             BIGSERIAL PRIMARY KEY,
           batch_id       BIGINT NOT NULL,
           seq            BIGINT,                 -- row number in the CSV (one per flight)
           kafka_ts       TIMESTAMPTZ NOT NULL,   -- when the producer sent the flight
           processed_at   TIMESTAMPTZ NOT NULL,   -- when Spark predicted it
           fl_date        DATE,
           airline_code   TEXT,
           airline        TEXT,
           fl_number      INTEGER,
           origin         TEXT,
           origin_city    TEXT,
           dest           TEXT,
           dest_city      TEXT,
           crs_dep_time   INTEGER,
           crs_arr_time   INTEGER,
           distance       DOUBLE PRECISION,
           p_delay        DOUBLE PRECISION NOT NULL,  -- predicted probability of a delay
           prediction     INTEGER NOT NULL,           -- 1 = predicted delayed
           dep_delay      DOUBLE PRECISION,           -- actual departure delay (minutes)
           arr_delay      DOUBLE PRECISION,           -- actual arrival delay (minutes)
           actual_delayed INTEGER,                    -- 1/0, NULL if cancelled or diverted
           cancelled      INTEGER,
           diverted       INTEGER,
           dep_n_3h           DOUBLE PRECISION,  -- live airport features
           dep_delay_mean_3h  DOUBLE PRECISION,
           dep_late_rate_3h   DOUBLE PRECISION,
           dep_n_24h          DOUBLE PRECISION,
           dep_delay_mean_24h DOUBLE PRECISION,
           dep_late_rate_24h  DOUBLE PRECISION)""",
    # tables made by earlier versions of this job
    *[f"ALTER TABLE predictions ADD COLUMN IF NOT EXISTS {c} {t}"
      for c, t in [("seq", "BIGINT"), ("dep_delay", "DOUBLE PRECISION")]
      + [(f.lower(), "DOUBLE PRECISION") for f in LIVE_FEATURES]],
    "CREATE INDEX IF NOT EXISTS predictions_fl_date_idx ON predictions (fl_date)",
    "CREATE INDEX IF NOT EXISTS predictions_processed_at_idx ON predictions (processed_at)",
    "CREATE INDEX IF NOT EXISTS predictions_seq_idx ON predictions (seq)",
    "CREATE INDEX IF NOT EXISTS predictions_batch_id_idx ON predictions (batch_id)",
    """CREATE TABLE IF NOT EXISTS batch_metrics (
           batch_id    BIGINT PRIMARY KEY,
           n_rows      INTEGER NOT NULL,
           started_at  TIMESTAMPTZ NOT NULL,
           finished_at TIMESTAMPTZ NOT NULL,
           seconds     DOUBLE PRECISION NOT NULL)""",
]

METRICS_SCHEMA = StructType([
    StructField("batch_id", LongType()),
    StructField("n_rows", IntegerType()),
    StructField("started_at", TimestampType()),
    StructField("finished_at", TimestampType()),
    StructField("seconds", DoubleType()),
])

spark = SparkSession.builder.appName("flight-delay-streaming").getOrCreate()
spark.sparkContext.setLogLevel("WARN")


def run_sql(*statements: str) -> None:
    """Run DDL/DML statements in PostgreSQL through the JDBC driver Spark already has."""
    props = spark._jvm.java.util.Properties()
    props.setProperty("user", PG_USER)
    props.setProperty("password", PG_PASSWORD)
    conn = spark._jvm.org.postgresql.Driver().connect(PG_URL, props)
    try:
        stmt = conn.createStatement()
        for s in statements:
            stmt.execute(s)
    finally:
        conn.close()


if not os.path.exists(os.path.join(MODEL_DIR, "metadata")):
    raise SystemExit(f"no trained model in {MODEL_DIR}: run spark/jobs/train_model.py first")
model = PipelineModel.load(MODEL_DIR)
run_sql(*DDL)
print(f"model loaded from {MODEL_DIR}; tables ready; reading topic '{TOPIC}' at {BOOTSTRAP}", flush=True)

flights = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", BOOTSTRAP)
           .option("subscribe", TOPIC)
           .option("startingOffsets", "earliest")      # first start: read everything sent so far
           .option("maxOffsetsPerTrigger", MAX_OFFSETS)  # cap the batch size when catching up
           .load()
           .select(F.from_json(F.col("value").cast("string"), SCHEMA).alias("f"),
                   F.col("timestamp").alias("kafka_ts"))
           .select("f.*", "kafka_ts"))


def predict(batch: DataFrame, batch_id: int, started: datetime) -> DataFrame:
    arrived = (F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0) & F.col("ARR_DELAY").isNotNull()
    return model.transform(batch).select(
        F.lit(batch_id).cast("long").alias("batch_id"),
        F.col("SEQ").alias("seq"),
        "kafka_ts",
        F.lit(started).cast("timestamp").alias("processed_at"),
        F.to_date("FL_DATE").alias("fl_date"),
        F.col("AIRLINE_CODE").alias("airline_code"),
        F.col("AIRLINE").alias("airline"),
        F.col("FL_NUMBER").alias("fl_number"),
        F.col("ORIGIN").alias("origin"),
        F.col("ORIGIN_CITY").alias("origin_city"),
        F.col("DEST").alias("dest"),
        F.col("DEST_CITY").alias("dest_city"),
        F.col("CRS_DEP_TIME").cast("int").alias("crs_dep_time"),
        F.col("CRS_ARR_TIME").cast("int").alias("crs_arr_time"),
        F.col("DISTANCE").alias("distance"),
        vector_to_array("probability")[1].alias("p_delay"),
        F.col("prediction").cast("int").alias("prediction"),
        F.col("DEP_DELAY").alias("dep_delay"),
        F.col("ARR_DELAY").alias("arr_delay"),
        F.when(arrived, (F.col("ARR_DELAY") > DELAY_THRESHOLD_MIN).cast("int")).alias("actual_delayed"),
        F.col("CANCELLED").cast("int").alias("cancelled"),
        F.col("DIVERTED").cast("int").alias("diverted"),
        *[F.col(c).alias(c.lower()) for c in LIVE_FEATURES],
    )


def history(batch_id: int, first_day) -> DataFrame:
    """Flights of the earlier batches whose departures can fall into this batch's windows."""
    since = first_day - timedelta(days=HISTORY_DAYS)
    sql = ('(SELECT seq AS "SEQ", origin AS "ORIGIN", to_char(fl_date, \'YYYY-MM-DD\') AS "FL_DATE", '
           'crs_dep_time::float8 AS "CRS_DEP_TIME", dep_delay AS "DEP_DELAY", cancelled::float8 AS "CANCELLED" '
           f"FROM predictions WHERE batch_id < {batch_id} AND fl_date >= DATE '{since.isoformat()}') AS history")
    return spark.read.jdbc(PG_URL, sql, properties=PG_PROPS)


def process_batch(batch: DataFrame, batch_id: int) -> None:
    started = datetime.now(timezone.utc)
    t0 = time.time()
    batch = batch.persist()   # read from Kafka once, used for the features and the predictions
    try:
        _process(batch, batch_id, started, t0)
    finally:
        batch.unpersist()


def _process(batch: DataFrame, batch_id: int, started: datetime, t0: float) -> None:
    first_day = batch.agg(F.min(F.to_date("FL_DATE"))).first()[0]
    if first_day is None:
        return
    # departures of the earlier batches plus this batch's own flights
    events = history(batch_id, first_day).unionByName(batch.select(*EVENT_COLUMNS))
    preds = predict(add_live_features(batch, events), batch_id, started)
    # A micro-batch holds at most MAX_OFFSETS_PER_TRIGGER flights, so the predictions are
    # collected once. Every Spark job that touches the model ships it to the tasks again
    # (25.3 MiB of serialized trees; the saved model is 7.9 MB of compressed Parquet on disk);
    # collecting keeps it to one such job per batch.
    rows = preds.collect()
    if not rows:
        return
    out = spark.createDataFrame(rows, preds.schema)

    # a replayed batch (after a crash) must not be stored twice
    run_sql(f"DELETE FROM predictions WHERE batch_id = {batch_id}",
            f"DELETE FROM batch_metrics WHERE batch_id = {batch_id}")
    out.write.jdbc(PG_URL, "predictions", mode="append", properties=PG_PROPS)

    secs = time.time() - t0
    finished = datetime.now(timezone.utc)
    (spark.createDataFrame([(batch_id, len(rows), started, finished, secs)], METRICS_SCHEMA)
          .write.jdbc(PG_URL, "batch_metrics", mode="append", properties=PG_PROPS))

    pred_rate = sum(r["prediction"] for r in rows) / len(rows)
    known = [r["actual_delayed"] for r in rows if r["actual_delayed"] is not None]
    actual = f"{sum(known) / len(known):.1%}" if known else "n/a"
    print(f"batch {batch_id}: {len(rows)} flights, predicted delayed {pred_rate:.1%}, "
          f"actually delayed {actual}, {secs:.1f}s", flush=True)
    if SHOW_ROWS:
        (out.select("fl_date", "airline_code", "fl_number", "origin", "dest", "crs_dep_time",
                    F.round("p_delay", 2).alias("p_delay"), "prediction", "arr_delay")
            .show(SHOW_ROWS, truncate=False))


query = (flights.writeStream
         .queryName("flight-delay-predictions")
         .foreachBatch(process_batch)
         .option("checkpointLocation", CHECKPOINT)
         .trigger(processingTime=TRIGGER)
         .start())
query.awaitTermination()
