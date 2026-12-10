"""Train the flight-delay classifier offline with Spark MLlib.

Run:
    docker compose exec spark /opt/spark/bin/spark-submit --master "local[8]" --driver-memory 10g /app/jobs/train_model.py

Steps (as in the course's "train offline, predict on the stream"):
  1. Split   - flights of 2019-2022 are history (training); 2023 is streamed
               later and also serves as the held-out test set.
  2. Pre-process - live airport features (features.py: recent departure delays
               at the origin airport, computed the same way by the streaming
               job), then date/time features, missing-value imputation, category
               encoding, historical delay rates (target encoding) and feature
               assembly, all inside one saved PipelineModel so streaming data is
               treated exactly like training data.
  3. Train   - Logistic Regression, Random Forest and Gradient-Boosted Trees.
               Models are compared on a validation period (Jul-Dec 2022).
  4. Threshold - the decision threshold of the best model is chosen on the same
               validation period (highest F1) and stored in the saved model.
  5. Evaluate - the best model is refit on 2019-2022 and evaluated on 2023.
  6. Save    - the fitted pipeline is saved to /models/flight_delay_model.

The feature set (FINAL_FEATURES) was chosen by comparing variants on the
validation period with feature_experiments.py; 2023 was not used for that.

Only information known at prediction time, one hour before the scheduled
departure, is used as input: airline, airports, schedule, distance and the
departures that have already happened at the origin airport. The flight's own
DEP_DELAY, TAXI_OUT etc. are only known after it has left and would leak the
answer.

Historical delay rates and leakage
----------------------------------
Features like "delay rate of this route" are computed from labels, so they can
leak the answer in two ways, and both are prevented:
  * Across time: rates are computed only from the training rows. Validation
    rows (Jul-Dec 2022), test rows (2023) and the stream never contribute.
  * Within the training rows: a row's own label must not be part of its own
    feature. Training rows therefore get out-of-fold rates: the training data
    is split into 5 folds and each fold is encoded with rates computed from the
    other 4. The saved model uses rates from all training rows, which is what
    new (validation/test/stream) flights see.
Rates are smoothed towards the overall delay rate, so rare groups do not get
extreme values.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from functools import reduce
from pathlib import Path

import numpy as np
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (Imputer, OneHotEncoder, SQLTransformer,
                                StringIndexer, TargetEncoder, VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from features import LIVE_FEATURES, add_live_features, read_flights_with_seq

DATA = "/data/processed/flights_1m.csv"
MODEL_DIR = "/models/flight_delay_model"
RES_DIR = Path("/docs/results")

DELAY_THRESHOLD_MIN = 15
TEST_START = "2023-01-01"  # first day of the test set and of the replayed stream
SEED = 42
N_FOLDS = 5
TE_SMOOTHING = 50.0
THRESHOLD_GRID = np.round(np.arange(0.30, 0.801, 0.01), 2)

# raw columns the producer will send and the pipeline needs as input
CATEGORICAL = ["AIRLINE_CODE", "ORIGIN", "DEST"]
RAW_NUMERIC = ["CRS_DEP_TIME", "CRS_ARR_TIME", "DISTANCE", "CRS_ELAPSED_TIME"]
# numeric features after the date/time transformer
TIME_NUMERIC = ["MONTH", "DAY_OF_WEEK", "DEP_HOUR", "ARR_HOUR", "DISTANCE", "CRS_ELAPSED_TIME"]
CALENDAR_NUMERIC = ["DAY_OF_MONTH", "HOLIDAY_DIST"]
HOLIDAY_WINDOW = 10  # days; HOLIDAY_DIST is -10..+10 around a holiday, 11 otherwise

# groups whose historical delay rate can become a feature (built in base_stages)
GROUP_KEYS = {
    "ORIGIN": "ORIGIN",
    "DEST": "DEST",
    "ROUTE": "concat(ORIGIN, '-', DEST)",
    "AIRLINE_ORIGIN": "concat(AIRLINE_CODE, '@', ORIGIN)",
    "ORIGIN_HOUR": "concat(ORIGIN, '#', CAST(floor(CRS_DEP_TIME / 100) AS INT))",
    "DEST_HOUR": "concat(DEST, '#', CAST(floor(CRS_ARR_TIME / 100) AS INT))",
    "AIRLINE_HOUR": "concat(AIRLINE_CODE, '#', CAST(floor(CRS_DEP_TIME / 100) AS INT))",
    "ORIGIN_MONTH": "concat(ORIGIN, '@', month(to_date(FL_DATE)))",
    "DEST_MONTH": "concat(DEST, '@', month(to_date(FL_DATE)))",
    "AIRLINE_MONTH": "concat(AIRLINE_CODE, '@m', month(to_date(FL_DATE)))",
}
V2_TE_KEYS = ("ORIGIN", "DEST", "ROUTE", "AIRLINE_ORIGIN", "ORIGIN_HOUR")


@dataclass(frozen=True)
class FeatureSet:
    te_keys: tuple                 # groups encoded as historical delay rates
    calendar: bool = False         # day of month and distance to a US holiday
    skip_years: tuple = ()         # training years left out (e.g. 2020, the COVID year)
    live: bool = False             # live airport features (features.py)


V2_FEATURES = FeatureSet(te_keys=V2_TE_KEYS)
# chosen on the validation period with feature_experiments.py (variant F): the live airport
# features add +0.010 AUC; extra month groups, calendar features and dropping 2020 did not help
FINAL_FEATURES = FeatureSet(te_keys=V2_TE_KEYS + ("DEST_HOUR", "AIRLINE_HOUR"), live=True)


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- holidays
def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th given weekday (Mon=0) of a month; n=-1 is the last one."""
    if n > 0:
        d = date(year, month, 1)
        d += timedelta(days=(weekday - d.weekday()) % 7)
        return d + timedelta(weeks=n - 1)
    d = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)


def us_travel_holidays(first_year: int = 2018, last_year: int = 2025) -> list:
    """Holidays with the biggest US air-travel peaks; the list is stored in the model."""
    days = []
    for y in range(first_year, last_year + 1):
        days += [date(y, 1, 1),                 # New Year's Day
                 _nth_weekday(y, 5, 0, -1),     # Memorial Day: last Monday of May
                 date(y, 7, 4),                 # Independence Day
                 _nth_weekday(y, 9, 0, 1),      # Labor Day: first Monday of September
                 _nth_weekday(y, 11, 3, 4),     # Thanksgiving: fourth Thursday of November
                 date(y, 12, 25)]               # Christmas
    return days


# ---------------------------------------------------------------- data
def load_data(spark: SparkSession) -> DataFrame:
    """Labelled flights with SEQ, the raw inputs and the live airport features."""
    raw = read_flights_with_seq(spark, DATA)
    flights = raw.select("SEQ", "FL_DATE", *CATEGORICAL,
                         *[F.col(c).cast("double").alias(c)
                           for c in RAW_NUMERIC + ["DEP_DELAY", "ARR_DELAY", "CANCELLED", "DIVERTED"]])
    # Live features: training flights count the departures of training flights; test flights
    # count only departures from TEST_START on, exactly like the stream, which starts empty.
    hist = flights.filter(F.col("FL_DATE") < TEST_START)
    test = flights.filter(F.col("FL_DATE") >= TEST_START)
    with_live = add_live_features(hist, hist).unionByName(add_live_features(test, test))
    return (with_live
            # the label (arrival delay) only exists for flights that arrived
            .filter((F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0) & F.col("ARR_DELAY").isNotNull())
            .withColumn("label", (F.col("ARR_DELAY") > DELAY_THRESHOLD_MIN).cast("double"))
            .withColumn("YEAR", F.year(F.to_date("FL_DATE")))
            .drop("DEP_DELAY")   # the flight's own departure delay must never be an input
            .cache())


def split(df: DataFrame):
    """history (2019-2022), test (2023), and history split into fit / validation."""
    history = df.filter(F.col("FL_DATE") < TEST_START)
    test = df.filter(F.col("FL_DATE") >= TEST_START)
    fit_part = history.filter(F.col("FL_DATE") < "2022-07-01")
    val_part = history.filter(F.col("FL_DATE") >= "2022-07-01")
    return history, test, fit_part, val_part


def prepare_training(d: DataFrame, fs: FeatureSet) -> DataFrame:
    """Drop skipped years, add class weights and a fixed random fold id; cache so folds stay stable."""
    if fs.skip_years:
        d = d.filter(~F.col("YEAR").isin(list(fs.skip_years)))
    pos_rate = d.agg(F.avg("label")).first()[0]
    w_pos, w_neg = 0.5 / pos_rate, 0.5 / (1 - pos_rate)  # delayed flights are only ~17%
    d = (d.withColumn("weight", F.when(F.col("label") == 1, w_pos).otherwise(w_neg))
          .withColumn("fold", (F.rand(SEED) * N_FOLDS).cast("int"))
          .cache())
    d.count()
    return d


# -------------------------------------------------------------- the pipeline
def numeric_features(fs: FeatureSet) -> list:
    return TIME_NUMERIC + (CALENDAR_NUMERIC if fs.calendar else []) + (LIVE_FEATURES if fs.live else [])


def base_stages(fs: FeatureSet):
    """Label-free pre-processing: time features, group keys, imputation, indexing."""
    cols = ["CAST(month(to_date(FL_DATE)) AS DOUBLE) AS MONTH",
            "CAST(dayofweek(to_date(FL_DATE)) AS DOUBLE) AS DAY_OF_WEEK",
            "CAST(floor(CRS_DEP_TIME / 100) AS DOUBLE) AS DEP_HOUR",
            "CAST(floor(CRS_ARR_TIME / 100) AS DOUBLE) AS ARR_HOUR"]
    if fs.calendar:
        holidays = ", ".join(f"DATE'{d.isoformat()}'" for d in us_travel_holidays())
        # signed distance in days to the nearest holiday (negative = before it)
        nearest = (f"aggregate(array({holidays}), 9999, (acc, h) -> "
                   f"CASE WHEN abs(datediff(to_date(FL_DATE), h)) < abs(acc) "
                   f"THEN datediff(to_date(FL_DATE), h) ELSE acc END)")
        cols += ["CAST(dayofmonth(to_date(FL_DATE)) AS DOUBLE) AS DAY_OF_MONTH",
                 f"CAST(CASE WHEN abs({nearest}) <= {HOLIDAY_WINDOW} THEN {nearest} "
                 f"ELSE {HOLIDAY_WINDOW + 1} END AS DOUBLE) AS HOLIDAY_DIST"]
    cols += [f"{expr} AS {key}" for key, expr in GROUP_KEYS.items()
             if key in fs.te_keys and key not in CATEGORICAL]
    features = SQLTransformer(statement=f"SELECT *, {', '.join(cols)} FROM __THIS__")
    numeric = numeric_features(fs)
    imputer = Imputer(strategy="median", inputCols=numeric, outputCols=[f"{c}_imp" for c in numeric])
    keys = CATEGORICAL + [k for k in fs.te_keys if k not in CATEGORICAL]
    # handleInvalid="keep": a value never seen in training gets its own index
    indexer = StringIndexer(inputCols=keys, outputCols=[f"{c}_idx" for c in keys], handleInvalid="keep")
    return [features, imputer, indexer]


def target_encoder(fs: FeatureSet) -> TargetEncoder:
    # unseen groups ("keep") get the overall delay rate of the training data
    return TargetEncoder(inputCols=[f"{k}_idx" for k in fs.te_keys],
                         outputCols=[f"{k}_delay_rate" for k in fs.te_keys],
                         labelCol="label", targetType="binary", handleInvalid="keep",
                         smoothing=TE_SMOOTHING)


def head_stages(fs: FeatureSet, one_hot: bool):
    """Stages after target encoding: numeric rate copies, optional one-hot encoding, assembler."""
    # TargetEncoder copies the "categorical" metadata of its input onto its output,
    # which makes trees treat the rates as categories; plain numeric copies fix that
    rates = [f"{k}_rate" for k in fs.te_keys]
    to_numeric = SQLTransformer(statement="SELECT *, " + ", ".join(
        f"({k}_delay_rate + 0.0) AS {k}_rate" for k in fs.te_keys) + " FROM __THIS__")
    numeric = [f"{c}_imp" for c in numeric_features(fs)]
    if one_hot:
        # linear model: one-hot encode categories and the cyclic time fields
        cyclic = ["MONTH_imp", "DAY_OF_WEEK_imp", "DEP_HOUR_imp", "ARR_HOUR_imp"]
        ohe_in = [f"{c}_idx" for c in CATEGORICAL] + cyclic
        ohe_out = [f"{c}_ohe" for c in ohe_in]
        stages = [to_numeric, OneHotEncoder(inputCols=ohe_in, outputCols=ohe_out, handleInvalid="keep")]
        cols = ohe_out + [c for c in numeric if c not in cyclic] + rates
    else:
        # trees: airports enter through their delay rates, which keeps the trees small
        stages = [to_numeric]
        cols = ["AIRLINE_CODE_idx"] + numeric + rates
    return stages + [VectorAssembler(inputCols=cols, outputCol="features", handleInvalid="keep")], cols


def make_classifier(name: str):
    if name == "LogisticRegression":
        # No StandardScaler stage: Spark's LogisticRegression standardizes the features
        # internally (standardization=True by default) and reports coefficients on the
        # original scale. The tree models do not need scaled features at all.
        return LogisticRegression(weightCol="weight", maxIter=100, regParam=0.001, elasticNetParam=0.0), True
    if name == "RandomForest":
        return RandomForestClassifier(weightCol="weight", numTrees=100, maxDepth=12, maxBins=64,
                                      subsamplingRate=0.7, featureSubsetStrategy="sqrt",
                                      minInstancesPerNode=20, seed=SEED), False
    if name == "GBT":
        return GBTClassifier(weightCol="weight", maxIter=100, maxDepth=6, maxBins=64, stepSize=0.1,
                             subsamplingRate=0.8, minInstancesPerNode=20, seed=SEED), False
    raise ValueError(name)


def fit_model(name: str, train: DataFrame, fs: FeatureSet):
    """Fit preprocessing + target encoding + classifier without target leakage.

    Returns (pipeline_model, out_of_fold_train_predictions, feature_cols, cached_frames).
    """
    clf, one_hot = make_classifier(name)
    prep = Pipeline(stages=base_stages(fs)).fit(train)
    t = prep.transform(train).cache()

    # rates for new data: computed from all training rows
    te_full = target_encoder(fs).fit(t)

    # rates for the training rows themselves: out-of-fold
    parts = []
    for k in range(N_FOLDS):
        te_k = target_encoder(fs).fit(t.filter(F.col("fold") != k))
        parts.append(te_k.transform(t.filter(F.col("fold") == k)))
    oof = reduce(DataFrame.unionByName, parts).cache()

    head, cols = head_stages(fs, one_hot)
    head_model = Pipeline(stages=head + [clf]).fit(oof)

    model = PipelineModel(stages=prep.stages + [te_full] + head_model.stages)
    train_pred = head_model.transform(oof)
    return model, train_pred, cols, [t, oof]


def release(dfs):
    for d in dfs:
        d.unpersist()


# ---------------------------------------------------------------- evaluation
def evaluate(pred: DataFrame, threshold: float | None = None) -> dict:
    """Metrics of a prediction frame; with `threshold`, predictions are p(delay) > threshold."""
    pred = pred.cache()
    yhat = (vector_to_array("probability")[1] > threshold).cast("double") if threshold is not None \
        else F.col("prediction")
    cm = {(r["label"], r["yhat"]): r["count"]
          for r in pred.groupBy("label", yhat.alias("yhat")).count().collect()}
    tp, fp = cm.get((1.0, 1.0), 0), cm.get((0.0, 1.0), 0)
    tn, fn = cm.get((0.0, 0.0), 0), cm.get((1.0, 0.0), 0)
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "auc_roc": BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(pred),
        "auc_pr": BinaryClassificationEvaluator(metricName="areaUnderPR").evaluate(pred),
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "rows": n,
    }
    pred.unpersist()
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def threshold_curve(pred: DataFrame) -> list:
    """Precision, recall, F1 and accuracy for every threshold in THRESHOLD_GRID."""
    pdf = pred.select(vector_to_array("probability")[1].alias("p"), "label").toPandas()
    p, y = pdf["p"].to_numpy(), pdf["label"].to_numpy() == 1
    rows = []
    for t in THRESHOLD_GRID:
        yhat = p > t   # the same rule Spark applies with thresholds [1 - t, t]
        tp, fp = int((yhat & y).sum()), int((yhat & ~y).sum())
        fn = int((~yhat & y).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn)
        rows.append({"threshold": float(t), "precision": round(prec, 4), "recall": round(rec, 4),
                     "f1": round(2 * prec * rec / (prec + rec) if prec + rec else 0.0, 4),
                     "accuracy": round(float((yhat == y).mean()), 4),
                     "predicted_delayed": round(float(yhat.mean()), 4)})
    return rows


def best_threshold(curve: list) -> float:
    return max(curve, key=lambda r: r["f1"])["threshold"]


def fmt(m: dict) -> str:
    return (f"AUC={m['auc_roc']:.3f}  AUC-PR={m['auc_pr']:.3f}  acc={m['accuracy']:.3f}  "
            f"prec={m['precision']:.3f}  rec={m['recall']:.3f}  F1={m['f1']:.3f}")


# ---------------------------------------------------------------- main
def main() -> None:
    fs = FINAL_FEATURES
    RES_DIR.mkdir(parents=True, exist_ok=True)
    spark = SparkSession.builder.appName("train-flight-delay-model").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    log(f"feature set: {fs}")

    history, test, fit_part, val_part = split(load_data(spark))
    history = prepare_training(history, fs)
    fit_part = prepare_training(fit_part, fs)
    val_part = val_part.cache()
    test = test.cache()
    pos_rate_hist = history.agg(F.avg("label")).first()[0]

    split_info = {
        "train (2019-2022)": history.count(),
        "  model selection: fit (2019 - Jun 2022)": fit_part.count(),
        "  model selection: validation (Jul-Dec 2022)": val_part.count(),
        "test (2023, also streamed)": test.count(),
        "delayed rate in training data": round(pos_rate_hist, 4),
        "training years left out": list(fs.skip_years),
    }
    for k, v in split_info.items():
        log(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}")

    # ----------------------------------------------- 1) model selection
    results, curves = {}, {}
    for name in ["LogisticRegression", "RandomForest", "GBT"]:
        log(f"training {name} on the fit period ...")
        t0 = time.time()
        model, train_pred, _, cached = fit_model(name, fit_part, fs)
        secs = time.time() - t0
        val_pred = model.transform(val_part).cache()
        metrics = evaluate(val_pred)
        curve = threshold_curve(val_pred)
        val_pred.unpersist()
        # train score on out-of-fold features (what the classifier saw): a large gap = overfitting
        train_m = evaluate(train_pred)
        release(cached)
        t_best = best_threshold(curve)
        metrics.update(train_auc_roc=train_m["auc_roc"], train_f1=train_m["f1"], train_seconds=round(secs, 1),
                       best_threshold=t_best, f1_at_best_threshold=next(r["f1"] for r in curve
                                                                         if r["threshold"] == t_best))
        results[name], curves[name] = metrics, curve
        log(f"  {name}: validation {fmt(metrics)}  ({secs:.0f}s)")
        log(f"  {name}: best threshold {t_best:.2f} -> F1={metrics['f1_at_best_threshold']:.3f}; "
            f"train AUC={train_m['auc_roc']:.3f} (gap {train_m['auc_roc'] - metrics['auc_roc']:+.3f})")

    best_name = max(results, key=lambda k: results[k]["auc_roc"])
    threshold = results[best_name]["best_threshold"]
    log(f"best model on validation (by AUC): {best_name}; decision threshold {threshold:.2f} (best validation F1)")

    # ----------------------------------------------- 2) refit + test on 2023
    log(f"refitting {best_name} on all of 2019-2022 ...")
    t0 = time.time()
    final_model, train_pred, feature_cols, cached = fit_model(best_name, history, fs)
    refit_secs = time.time() - t0
    # stored in the model, so the stream predicts "delayed" when p(delay) > threshold
    final_model.stages[-1].setThresholds([1.0 - threshold, threshold])
    test_pred = final_model.transform(test).cache()
    test_metrics = evaluate(test_pred)
    test_at_05 = evaluate(test_pred, threshold=0.5)
    log(f"TEST 2023 ({best_name}, threshold {threshold:.2f}): {fmt(test_metrics)}")
    log(f"TEST 2023 ({best_name}, threshold 0.50): {fmt(test_at_05)}")
    train_metrics = evaluate(train_pred)
    log(f"TRAIN 2019-2022 ({best_name}, out-of-fold features): {fmt(train_metrics)}")
    log(f"overfitting check, train - test AUC: {train_metrics['auc_roc'] - test_metrics['auc_roc']:+.3f}")

    # naive baseline: always predict "on time"
    baseline_acc = 1 - test.agg(F.avg("label")).first()[0]
    log(f"baseline 'always on time' accuracy on 2023: {baseline_acc:.3f}")

    # comparison with the earlier models
    previous = {}
    for tag, fname in [("v1", "model_metrics_v1_baseline.json"), ("v2", "model_metrics_v2.json")]:
        path = RES_DIR / fname
        if path.exists():
            prev = json.loads(path.read_text())
            previous[f"{tag}_test_2023"] = prev["test_2023"]
            log(f"{tag} ({prev['best_model']}) TEST 2023: {fmt(prev['test_2023'])}")

    # feature importances (tree models)
    importances = None
    clf_model = final_model.stages[-1]
    if hasattr(clf_model, "featureImportances"):
        imp = clf_model.featureImportances.toArray()
        importances = dict(sorted(((c.replace("_idx", "").replace("_imp", ""), round(float(v), 4))
                                   for c, v in zip(feature_cols, imp)), key=lambda kv: -kv[1]))
        log(f"feature importances: {importances}")

    # a few example predictions, like the course's "findings" slide
    log("example predictions on 2023 flights:")
    (test_pred.select("FL_DATE", "AIRLINE_CODE", "ORIGIN", "DEST", "CRS_DEP_TIME",
                      F.round(vector_to_array("probability")[1], 2).alias("probability"),
                      "prediction", "ARR_DELAY", "label")
              .orderBy(F.rand(SEED)).show(10, truncate=False))

    # ------------------------------------------------------------ save
    final_model.write().overwrite().save(MODEL_DIR)
    log(f"saved pipeline model to {MODEL_DIR}")

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "version": "v3: live airport features, more delay-rate groups, threshold chosen on validation",
        "label": f"ARR_DELAY > {DELAY_THRESHOLD_MIN} minutes",
        "input_columns": ["FL_DATE"] + CATEGORICAL + RAW_NUMERIC + (LIVE_FEATURES if fs.live else []),
        "feature_set": asdict(fs),
        "features": feature_cols,
        "target_encoding": {"groups": list(fs.te_keys), "folds": N_FOLDS, "smoothing": TE_SMOOTHING,
                            "fit_on": "training rows only"},
        "split": split_info,
        "validation_jul_dec_2022": results,
        "best_model": best_name,
        "decision_threshold": {"value": threshold, "chosen_by": "highest F1 on Jul-Dec 2022",
                               "validation_curve": [r for r in curves[best_name]
                                                    if round(r["threshold"] * 100) % 5 == 0]},
        "test_2023": test_metrics,
        "test_2023_at_threshold_0.5": test_at_05,
        "train_2019_2022_out_of_fold": train_metrics,
        "overfitting_gap_auc": round(train_metrics["auc_roc"] - test_metrics["auc_roc"], 4),
        "test_baseline_always_on_time_accuracy": round(baseline_acc, 4),
        **previous,
        "refit_seconds": round(refit_secs, 1),
        "feature_importances": importances,
        "model_path": MODEL_DIR,
    }
    with open(RES_DIR / "model_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    log("saved docs/results/model_metrics.json")
    release(cached)
    spark.stop()


if __name__ == "__main__":
    main()
