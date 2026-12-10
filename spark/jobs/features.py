"""Live airport features, shared by training, the streaming job and the stream check.

A prediction for a flight is made LEAD_MIN minutes before its scheduled
departure. At that moment some flights at the same origin airport have already
left, and how late they left says a lot about the airport's current state
(weather, congestion, ground delays). For each flight and each window of
WINDOWS_H hours before the prediction time the features are:

    DEP_N_<h>H           departures from the origin airport in the window
    DEP_DELAY_MEAN_<h>H  their mean departure delay (minutes)
    DEP_LATE_RATE_<h>H   the share of them that left more than 15 minutes late

Only departures that really happened before the prediction time count
(actual departure = scheduled departure + DEP_DELAY), so a flight never sees
its own outcome or any later information. Times are local times of the origin
airport; all events of one airport are in the same time zone.

Why the streaming job computes exactly the same values
------------------------------------------------------
The CSV is sorted by date and scheduled departure time, the producer sends it
in that order, and Kafka partitions messages by ORIGIN. A departure counts for
flight f only if it happened before f's prediction time, i.e. at least an hour
before f's scheduled departure. Departures more than 60 minutes early are
ignored, so every counted flight is scheduled before f, comes earlier in the
same partition and has been read by the time f is. The streaming job therefore
always has all the departures the batch computation uses. Departures more than
24 hours late (51 of 1M flights) are ignored too, which bounds how far back the
stream has to look (HISTORY_DAYS).

Arrivals at the origin airport would also be informative, but they come from
flights of other partitions, so the stream could not guarantee to have read
them in time; they are left out to keep stream and batch results identical.
"""
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import LongType, StructField

LEAD_MIN = 60                     # predictions are made one hour before the scheduled departure
WINDOWS_H = (3, 24)
LATE_MIN = 15
MIN_DEP_DELAY, MAX_DEP_DELAY = -60, 24 * 60
HISTORY_DAYS = 3                  # stream: flight dates the history must cover before a batch
LIVE_FEATURES = [name for h in WINDOWS_H
                 for name in (f"DEP_N_{h}H", f"DEP_DELAY_MEAN_{h}H", f"DEP_LATE_RATE_{h}H")]
# columns a flight needs to contribute departure events
EVENT_COLUMNS = ["SEQ", "ORIGIN", "FL_DATE", "CRS_DEP_TIME", "DEP_DELAY", "CANCELLED"]


def read_flights_with_seq(spark: SparkSession, path: str) -> DataFrame:
    """The CSV with SEQ = 1-based data row number, exactly as the producer numbers the flights."""
    raw = spark.read.option("header", True).csv(path)
    return spark.createDataFrame(
        raw.rdd.zipWithIndex().map(lambda r: tuple(r[0]) + (r[1] + 1,)),
        raw.schema.add(StructField("SEQ", LongType())))


def _scheduled_minutes() -> F.Column:
    """Scheduled departure as minutes since 1970-01-01 in the airport's local time."""
    day = F.datediff(F.to_date("FL_DATE"), F.lit("1970-01-01").cast("date"))
    hhmm = F.col("CRS_DEP_TIME")
    return day * 1440 + F.floor(hhmm / 100) * 60 + hhmm % 100


def add_live_features(flights: DataFrame, history: DataFrame) -> DataFrame:
    """Add LIVE_FEATURES to `flights`, counting the departures of the flights in `history`.

    `flights` needs SEQ, ORIGIN, FL_DATE and CRS_DEP_TIME; `history` needs EVENT_COLUMNS and
    may contain `flights` itself. Flights without any departure in a window get a count of 0
    and no mean/rate (the model's imputer fills those).
    """
    # One table per airport with both kinds of rows, ordered by time in half minutes:
    # departures at even keys, prediction times one half minute earlier at odd keys, so a
    # window ending at a prediction row holds exactly the departures before that time.
    queries = flights.select(
        F.col("ORIGIN").alias("AIRPORT"),
        (2 * (_scheduled_minutes() - LEAD_MIN) - 1).cast("long").alias("KEY"),
        F.lit(0).alias("IS_EVENT"),
        F.lit(None).cast("double").alias("DELAY"),
        F.lit(None).cast("int").alias("LATE"),
        F.col("SEQ"))
    delay = F.col("DEP_DELAY").cast("double")
    events = (history
              .filter((F.col("CANCELLED").cast("double") == 0)
                      & delay.between(MIN_DEP_DELAY, MAX_DEP_DELAY))
              .select(F.col("ORIGIN").alias("AIRPORT"),
                      (2 * (_scheduled_minutes() + delay)).cast("long").alias("KEY"),
                      F.lit(1).alias("IS_EVENT"),
                      delay.alias("DELAY"),
                      (delay > LATE_MIN).cast("int").alias("LATE"),
                      F.lit(None).cast("long").alias("SEQ")))

    cols = []
    for h in WINDOWS_H:
        w = Window.partitionBy("AIRPORT").orderBy("KEY").rangeBetween(-(2 * h * 60 - 1), 0)
        n = F.sum("IS_EVENT").over(w)
        cols += [n.cast("double").alias(f"DEP_N_{h}H"),
                 (F.sum("DELAY").over(w) / n).alias(f"DEP_DELAY_MEAN_{h}H"),
                 (F.sum("LATE").over(w) / n).alias(f"DEP_LATE_RATE_{h}H")]
    live = (queries.unionByName(events)
            .select("SEQ", "IS_EVENT", *cols)
            .filter(F.col("IS_EVENT") == 0)
            .drop("IS_EVENT"))
    return flights.join(live, "SEQ", "left")
