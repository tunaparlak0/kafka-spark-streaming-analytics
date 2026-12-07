"""Exploratory data analysis of the 1M-row flights sample.

Run:
    docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/eda.py

Writes figures to docs/figures/ and summary numbers to docs/results/eda_stats.json.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from pyspark.sql import SparkSession  # noqa: E402
from pyspark.sql import functions as F  # noqa: E402

DATA = "/data/processed/flights_1m.csv"
FIG_DIR = Path("/docs/figures")
RES_DIR = Path("/docs/results")
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

DELAY_CAUSES = ["DELAY_DUE_CARRIER", "DELAY_DUE_WEATHER", "DELAY_DUE_NAS",
                "DELAY_DUE_SECURITY", "DELAY_DUE_LATE_AIRCRAFT"]

spark = SparkSession.builder.appName("flights-eda").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

raw = spark.read.option("header", True).csv(DATA)
df = (raw
      .withColumn("FL_DATE", F.to_date("FL_DATE"))
      .withColumn("YEAR", F.year("FL_DATE"))
      .withColumn("MONTH", F.month("FL_DATE"))
      .withColumn("DAY_OF_WEEK", F.dayofweek("FL_DATE"))
      .withColumn("DEP_HOUR", (F.col("CRS_DEP_TIME").cast("int") / 100).cast("int"))
      .withColumn("ARR_DELAY", F.col("ARR_DELAY").cast("double"))
      .withColumn("CANCELLED", F.col("CANCELLED").cast("double"))
      .withColumn("DIVERTED", F.col("DIVERTED").cast("double"))
      .withColumn("DISTANCE", F.col("DISTANCE").cast("double")))
for c in DELAY_CAUSES:
    df = df.withColumn(c, F.col(c).cast("double"))
df.cache()

# flights that actually arrived: the ones the model is trained on
arrived = (df.filter((F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0)
                     & F.col("ARR_DELAY").isNotNull())
             .withColumn("DELAYED", (F.col("ARR_DELAY") > 15).cast("int")))
arrived.cache()

stats = {}
stats["rows"] = df.count()
stats["columns"] = len(raw.columns)
stats["arrived_rows"] = arrived.count()
stats["cancelled_rate"] = df.agg(F.avg("CANCELLED")).first()[0]
stats["diverted_rate"] = df.agg(F.avg("DIVERTED")).first()[0]
stats["delayed_rate"] = arrived.agg(F.avg("DELAYED")).first()[0]
stats["airlines"] = df.select("AIRLINE_CODE").distinct().count()
stats["origin_airports"] = df.select("ORIGIN").distinct().count()
stats["date_range"] = [str(v) for v in df.agg(F.min("FL_DATE"), F.max("FL_DATE")).first()]
stats["missing_values"] = {
    c: int(v) for c, v in
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]).first().asDict().items()
    if v
}
desc = arrived.select(F.mean("ARR_DELAY"), F.expr("percentile_approx(ARR_DELAY, 0.5)"),
                      F.stddev("ARR_DELAY"), F.min("ARR_DELAY"), F.max("ARR_DELAY")).first()
stats["arr_delay"] = dict(zip(["mean", "median", "std", "min", "max"], [float(v) for v in desc]))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print(f"saved docs/figures/{name}")


# 1) flights and delay rate per year
by_year = (df.groupBy("YEAR").agg(F.count("*").alias("flights"),
                                  F.avg("CANCELLED").alias("cancel_rate"))
             .join(arrived.groupBy("YEAR").agg(F.avg("DELAYED").alias("delay_rate")), "YEAR")
             .orderBy("YEAR").toPandas())
stats["by_year"] = by_year.to_dict(orient="records")
fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax1.bar(by_year.YEAR.astype(str), by_year.flights, color="#9CB8D9")
ax1.set_ylabel("Flights in sample")
ax2 = ax1.twinx()
ax2.plot(by_year.YEAR.astype(str), by_year.delay_rate * 100, color="#C0392B", marker="o", label="Delayed")
ax2.plot(by_year.YEAR.astype(str), by_year.cancel_rate * 100, color="#7F8C8D", marker="s", label="Cancelled")
ax2.set_ylabel("Rate (%)")
ax2.set_ylim(0, by_year.delay_rate.max() * 100 * 1.25)
ax2.legend(loc="upper center", ncol=2)
ax1.set_title("Flights and delay/cancellation rate by year (2023: Jan-Aug)")
save(fig, "01_flights_by_year.png")

# 2) distribution of arrival delay
hist = (arrived.select(F.greatest(F.lit(-60.0), F.least(F.lit(180.0), "ARR_DELAY")).alias("d"))
               .groupBy((F.floor(F.col("d") / 5) * 5).alias("bin")).count().orderBy("bin").toPandas())
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(hist.bin, hist["count"], width=5, align="edge",
       color=["#C0392B" if b >= 15 else "#9CB8D9" for b in hist.bin])
ax.axvline(15, color="black", linestyle="--", linewidth=1)
ax.text(17, ax.get_ylim()[1] * 0.9, "15 min threshold", fontsize=9)
ax.set_xlabel("Arrival delay (minutes, clipped to [-60, 180])")
ax.set_ylabel("Flights")
ax.set_title("Distribution of arrival delay")
save(fig, "02_arrival_delay_distribution.png")

# 3) delay rate by airline
by_airline = (arrived.groupBy("AIRLINE").agg(F.count("*").alias("flights"), F.avg("DELAYED").alias("delay_rate"))
                     .orderBy("delay_rate").toPandas())
stats["by_airline"] = by_airline.to_dict(orient="records")
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(by_airline.AIRLINE, by_airline.delay_rate * 100, color="#9CB8D9")
ax.axvline(stats["delayed_rate"] * 100, color="#C0392B", linestyle="--", linewidth=1, label="Overall")
ax.set_xlabel("Delayed flights (%)")
ax.set_title("Delay rate by airline")
ax.legend()
save(fig, "03_delay_rate_by_airline.png")

# 4) delay rate by scheduled departure hour
by_hour = arrived.groupBy("DEP_HOUR").agg(F.count("*").alias("flights"),
                                          F.avg("DELAYED").alias("delay_rate")).orderBy("DEP_HOUR").toPandas()
stats["by_dep_hour"] = by_hour.to_dict(orient="records")
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(by_hour.DEP_HOUR, by_hour.delay_rate * 100, color="#9CB8D9")
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Scheduled departure hour (local time)")
ax.set_ylabel("Delayed flights (%)")
ax.set_title("Delay rate by scheduled departure hour")
save(fig, "04_delay_rate_by_hour.png")

# 5) delay rate by month and by day of week
by_month = arrived.groupBy("MONTH").agg(F.avg("DELAYED").alias("delay_rate")).orderBy("MONTH").toPandas()
by_dow = arrived.groupBy("DAY_OF_WEEK").agg(F.avg("DELAYED").alias("delay_rate")).orderBy("DAY_OF_WEEK").toPandas()
stats["by_month"] = by_month.to_dict(orient="records")
stats["by_day_of_week"] = by_dow.to_dict(orient="records")
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
a.bar(by_month.MONTH, by_month.delay_rate * 100, color="#9CB8D9")
a.set_xticks(range(1, 13))
a.set_xlabel("Month")
a.set_ylabel("Delayed flights (%)")
a.set_title("By month")
b.bar(["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"], by_dow.delay_rate * 100, color="#9CB8D9")
b.set_title("By day of week")
save(fig, "05_delay_rate_by_month_and_weekday.png")

# 6) share of delay minutes by cause (only reported for delayed flights)
causes = df.select([F.sum(c).alias(c) for c in DELAY_CAUSES]).first().asDict()
total = sum(v for v in causes.values() if v)
stats["delay_cause_share"] = {k.replace("DELAY_DUE_", "").lower(): v / total for k, v in causes.items()}
fig, ax = plt.subplots(figsize=(7, 4.5))
labels = ["Carrier", "Weather", "Air system (NAS)", "Security", "Late aircraft"]
ax.barh(labels, [causes[c] / total * 100 for c in DELAY_CAUSES], color="#9CB8D9")
ax.set_xlabel("Share of delay minutes (%)")
ax.set_title("What causes delays?")
save(fig, "06_delay_causes.png")

# 7) busiest origin airports and their delay rates
top_airports = (arrived.groupBy("ORIGIN").agg(F.count("*").alias("flights"), F.avg("DELAYED").alias("delay_rate"))
                       .orderBy(F.desc("flights")).limit(15).toPandas())
stats["top_origin_airports"] = top_airports.to_dict(orient="records")
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(top_airports.ORIGIN, top_airports.delay_rate * 100, color="#9CB8D9")
ax.axhline(stats["delayed_rate"] * 100, color="#C0392B", linestyle="--", linewidth=1, label="Overall")
ax.set_ylabel("Delayed flights (%)")
ax.set_title("Delay rate at the 15 busiest origin airports")
ax.legend()
save(fig, "07_delay_rate_top_airports.png")

with open(RES_DIR / "eda_stats.json", "w") as f:
    json.dump(stats, f, indent=2, default=str)
print("saved docs/results/eda_stats.json")
print(json.dumps({k: stats[k] for k in ["rows", "arrived_rows", "delayed_rate", "cancelled_rate",
                                         "airlines", "origin_airports", "date_range"]}, indent=2, default=str))
spark.stop()
