"""Train the flight-delay classifier offline with Spark MLlib.

Run:
    docker compose exec spark /opt/spark/bin/spark-submit --master "local[8]" --driver-memory 10g /app/jobs/train_model.py

Steps (as in the course's "train offline, predict on the stream"):
  1. Split   - flights of 2019-2022 are history (training); 2023 is streamed
               later and also serves as the held-out test set.
  2. Pre-process - date/time features, missing-value imputation, category
               encoding, historical delay rates (target encoding) and feature
               assembly, all inside one saved PipelineModel so streaming data is
               treated exactly like training data.
  3. Train   - Logistic Regression, Random Forest and Gradient-Boosted Trees.
               Models are compared on a validation period (Jul-Dec 2022).
  4. Evaluate - the best model is refit on all of 2019-2022 and evaluated on 2023.
  5. Save    - the fitted pipeline is saved to /models/flight_delay_model.

Only information known before departure is used as input (airline, airports,
schedule, distance). Columns such as DEP_DELAY or TAXI_OUT are only known after
the flight has left and would leak the answer.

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
Rates are smoothed towards the overall delay rate, so rare routes do not get
extreme values.
"""
import json
import time
from datetime import datetime, timezone
from functools import reduce
from pathlib import Path

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                       RandomForestClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (Imputer, OneHotEncoder, SQLTransformer,
                                StringIndexer, TargetEncoder, VectorAssembler)
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

DATA = "/data/processed/flights_1m.csv"
MODEL_DIR = "/models/flight_delay_model"
RES_DIR = Path("/docs/results")
RES_DIR.mkdir(parents=True, exist_ok=True)

DELAY_THRESHOLD_MIN = 15
SEED = 42
N_FOLDS = 5
TE_SMOOTHING = 50.0

# raw columns the producer will send and the pipeline needs as input
CATEGORICAL = ["AIRLINE_CODE", "ORIGIN", "DEST"]
RAW_NUMERIC = ["CRS_DEP_TIME", "CRS_ARR_TIME", "DISTANCE", "CRS_ELAPSED_TIME"]
# numeric features after the date/time transformer
NUMERIC = ["MONTH", "DAY_OF_WEEK", "DEP_HOUR", "ARR_HOUR", "DISTANCE", "CRS_ELAPSED_TIME"]
# groups whose historical delay rate becomes a feature
TE_KEYS = ["ORIGIN", "DEST", "ROUTE", "AIRLINE_ORIGIN", "ORIGIN_HOUR"]
TE_COLS = [f"{k}_delay_rate" for k in TE_KEYS]
# TargetEncoder copies the "categorical" metadata of its input onto its output,
# which makes trees treat the rates as categories; plain numeric copies fix that
RATE_FEATURES = [f"{k}_rate" for k in TE_KEYS]

spark = SparkSession.builder.appName("train-flight-delay-model").getOrCreate()
spark.sparkContext.setLogLevel("WARN")


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- load + label
raw = spark.read.option("header", True).csv(DATA)
df = (raw.select("FL_DATE", *CATEGORICAL,
                 *[F.col(c).cast("double").alias(c) for c in RAW_NUMERIC],
                 F.col("ARR_DELAY").cast("double").alias("ARR_DELAY"),
                 F.col("CANCELLED").cast("double").alias("CANCELLED"),
                 F.col("DIVERTED").cast("double").alias("DIVERTED"))
         # the label (arrival delay) only exists for flights that arrived
         .filter((F.col("CANCELLED") == 0) & (F.col("DIVERTED") == 0) & F.col("ARR_DELAY").isNotNull())
         .withColumn("label", (F.col("ARR_DELAY") > DELAY_THRESHOLD_MIN).cast("double"))
         .withColumn("YEAR", F.year(F.to_date("FL_DATE"))))

history = df.filter(F.col("YEAR") <= 2022)
test = df.filter(F.col("YEAR") == 2023)
fit_part = history.filter(F.col("FL_DATE") < "2022-07-01")
val_part = history.filter(F.col("FL_DATE") >= "2022-07-01")


def prepare_training(d: DataFrame) -> DataFrame:
    """Add class weights and a fixed random fold id; cache so folds stay stable."""
    pos_rate = d.agg(F.avg("label")).first()[0]
    w_pos, w_neg = 0.5 / pos_rate, 0.5 / (1 - pos_rate)  # delayed flights are only ~17%
    d = (d.withColumn("weight", F.when(F.col("label") == 1, w_pos).otherwise(w_neg))
          .withColumn("fold", (F.rand(SEED) * N_FOLDS).cast("int"))
          .cache())
    d.count()
    return d


history = prepare_training(history)
fit_part = prepare_training(fit_part)
val_part = val_part.cache()
test = test.cache()
pos_rate_hist = history.agg(F.avg("label")).first()[0]

split_info = {
    "train (2019-2022)": history.count(),
    "  model selection: fit (2019 - Jun 2022)": fit_part.count(),
    "  model selection: validation (Jul-Dec 2022)": val_part.count(),
    "test (2023, also streamed)": test.count(),
    "delayed rate in training data": round(pos_rate_hist, 4),
}
for k, v in split_info.items():
    log(f"{k}: {v:,}" if isinstance(v, int) else f"{k}: {v}")


# -------------------------------------------------------------- the pipeline
def base_stages():
    """Label-free pre-processing: time features, group keys, imputation, indexing."""
    features = SQLTransformer(statement="""
        SELECT *,
               CAST(month(to_date(FL_DATE)) AS DOUBLE)      AS MONTH,
               CAST(dayofweek(to_date(FL_DATE)) AS DOUBLE)  AS DAY_OF_WEEK,
               CAST(floor(CRS_DEP_TIME / 100) AS DOUBLE)    AS DEP_HOUR,
               CAST(floor(CRS_ARR_TIME / 100) AS DOUBLE)    AS ARR_HOUR,
               concat(ORIGIN, '-', DEST)                    AS ROUTE,
               concat(AIRLINE_CODE, '@', ORIGIN)            AS AIRLINE_ORIGIN,
               concat(ORIGIN, '#', CAST(floor(CRS_DEP_TIME / 100) AS INT)) AS ORIGIN_HOUR
        FROM __THIS__""")
    imputer = Imputer(strategy="median", inputCols=NUMERIC, outputCols=[f"{c}_imp" for c in NUMERIC])
    keys = CATEGORICAL + [k for k in TE_KEYS if k not in CATEGORICAL]
    # handleInvalid="keep": a value never seen in training gets its own index
    indexer = StringIndexer(inputCols=keys, outputCols=[f"{c}_idx" for c in keys], handleInvalid="keep")
    return [features, imputer, indexer]


def target_encoder() -> TargetEncoder:
    # unseen groups ("keep") get the overall delay rate of the training data
    return TargetEncoder(inputCols=[f"{k}_idx" for k in TE_KEYS], outputCols=TE_COLS,
                         labelCol="label", targetType="binary", handleInvalid="keep",
                         smoothing=TE_SMOOTHING)


def head_stages(one_hot: bool):
    """Stages after target encoding: numeric rate copies, optional one-hot encoding, assembler."""
    to_numeric = SQLTransformer(statement="SELECT *, " + ", ".join(
        f"({src} + 0.0) AS {dst}" for src, dst in zip(TE_COLS, RATE_FEATURES)) + " FROM __THIS__")
    if one_hot:
        # linear model: one-hot encode categories and the cyclic time fields
        ohe_in = [f"{c}_idx" for c in CATEGORICAL] + ["MONTH_imp", "DAY_OF_WEEK_imp", "DEP_HOUR_imp", "ARR_HOUR_imp"]
        ohe_out = [f"{c}_ohe" for c in ohe_in]
        stages = [to_numeric, OneHotEncoder(inputCols=ohe_in, outputCols=ohe_out, handleInvalid="keep")]
        cols = ohe_out + ["DISTANCE_imp", "CRS_ELAPSED_TIME_imp"] + RATE_FEATURES
    else:
        # trees: airports enter through their delay rates, which keeps the trees small
        stages = [to_numeric]
        cols = ["AIRLINE_CODE_idx"] + [f"{c}_imp" for c in NUMERIC] + RATE_FEATURES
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


def fit_model(name: str, train: DataFrame):
    """Fit preprocessing + target encoding + classifier without target leakage.

    Returns (pipeline_model, out_of_fold_train_predictions, feature_cols).
    """
    clf, one_hot = make_classifier(name)
    prep = Pipeline(stages=base_stages()).fit(train)
    t = prep.transform(train).cache()

    # rates for new data: computed from all training rows
    te_full = target_encoder().fit(t)

    # rates for the training rows themselves: out-of-fold
    parts = []
    for k in range(N_FOLDS):
        te_k = target_encoder().fit(t.filter(F.col("fold") != k))
        parts.append(te_k.transform(t.filter(F.col("fold") == k)))
    oof = reduce(DataFrame.unionByName, parts).cache()

    head, cols = head_stages(one_hot)
    head_model = Pipeline(stages=head + [clf]).fit(oof)

    model = PipelineModel(stages=prep.stages + [te_full] + head_model.stages)
    train_pred = head_model.transform(oof)
    return model, train_pred, cols, [t, oof]


# ---------------------------------------------------------------- evaluation
auc_roc = BinaryClassificationEvaluator(metricName="areaUnderROC")
auc_pr = BinaryClassificationEvaluator(metricName="areaUnderPR")


def evaluate(pred: DataFrame) -> dict:
    pred = pred.cache()
    cm = {(r["label"], r["prediction"]): r["count"]
          for r in pred.groupBy("label", "prediction").count().collect()}
    tp, fp = cm.get((1.0, 1.0), 0), cm.get((0.0, 1.0), 0)
    tn, fn = cm.get((0.0, 0.0), 0), cm.get((1.0, 0.0), 0)
    n = tp + fp + tn + fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "auc_roc": auc_roc.evaluate(pred),
        "auc_pr": auc_pr.evaluate(pred),
        "accuracy": (tp + tn) / n,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "rows": n,
    }
    pred.unpersist()
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def fmt(m: dict) -> str:
    return (f"AUC={m['auc_roc']:.3f}  AUC-PR={m['auc_pr']:.3f}  acc={m['accuracy']:.3f}  "
            f"prec={m['precision']:.3f}  rec={m['recall']:.3f}  F1={m['f1']:.3f}")


def release(dfs):
    for d in dfs:
        d.unpersist()


# --------------------------------------------------- 1) model selection
results = {}
for name in ["LogisticRegression", "RandomForest", "GBT"]:
    log(f"training {name} on 2019 - Jun 2022 ...")
    t0 = time.time()
    model, train_pred, _, cached = fit_model(name, fit_part)
    secs = time.time() - t0
    metrics = evaluate(model.transform(val_part))
    # train score on out-of-fold features (what the classifier saw): a large gap = overfitting
    train_m = evaluate(train_pred)
    release(cached)
    metrics["train_auc_roc"] = train_m["auc_roc"]
    metrics["train_f1"] = train_m["f1"]
    metrics["train_seconds"] = round(secs, 1)
    results[name] = metrics
    log(f"  {name}: validation {fmt(metrics)}  ({secs:.0f}s)")
    log(f"  {name}: train AUC={train_m['auc_roc']:.3f} F1={train_m['f1']:.3f}  "
        f"(gap {train_m['auc_roc'] - metrics['auc_roc']:+.3f})")

best_name = max(results, key=lambda k: results[k]["auc_roc"])
log(f"best model on validation (by AUC): {best_name}")

# --------------------------------------------------- 2) refit + test on 2023
log(f"refitting {best_name} on all of 2019-2022 ...")
t0 = time.time()
final_model, train_pred, feature_cols, cached = fit_model(best_name, history)
refit_secs = time.time() - t0
test_pred = final_model.transform(test)
test_metrics = evaluate(test_pred)
log(f"TEST 2023 ({best_name}): {fmt(test_metrics)}")
train_metrics = evaluate(train_pred)
log(f"TRAIN 2019-2022 ({best_name}, out-of-fold features): {fmt(train_metrics)}")
log(f"overfitting check, train - test AUC: {train_metrics['auc_roc'] - test_metrics['auc_roc']:+.3f}")

# naive baseline: always predict "on time"
baseline_acc = 1 - test.agg(F.avg("label")).first()[0]
log(f"baseline 'always on time' accuracy on 2023: {baseline_acc:.3f}")

# comparison with the first model (no historical delay rates)
v1_path = RES_DIR / "model_metrics_v1_baseline.json"
v1 = json.loads(v1_path.read_text()) if v1_path.exists() else None
if v1:
    log(f"v1 (no delay-rate features, {v1['best_model']}) TEST 2023: {fmt(v1['test_2023'])}")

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
                  F.round("ROUTE_delay_rate", 3).alias("route_rate"),
                  F.round(vector_to_array("probability")[1], 2).alias("probability"),
                  "prediction", "ARR_DELAY", "label")
          .orderBy(F.rand(SEED)).show(10, truncate=False))

# ---------------------------------------------------------------- save
final_model.write().overwrite().save(MODEL_DIR)
log(f"saved pipeline model to {MODEL_DIR}")

report = {
    "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "version": "v2: with historical delay-rate features (out-of-fold target encoding)",
    "label": f"ARR_DELAY > {DELAY_THRESHOLD_MIN} minutes",
    "input_columns": ["FL_DATE"] + CATEGORICAL + RAW_NUMERIC,
    "features": feature_cols,
    "target_encoding": {"groups": TE_KEYS, "folds": N_FOLDS, "smoothing": TE_SMOOTHING,
                        "fit_on": "training rows only"},
    "split": split_info,
    "validation_jul_dec_2022": results,
    "best_model": best_name,
    "test_2023": test_metrics,
    "train_2019_2022_out_of_fold": train_metrics,
    "overfitting_gap_auc": round(train_metrics["auc_roc"] - test_metrics["auc_roc"], 4),
    "test_baseline_always_on_time_accuracy": round(baseline_acc, 4),
    "v1_test_2023": v1["test_2023"] if v1 else None,
    "refit_seconds": round(refit_secs, 1),
    "feature_importances": importances,
    "model_path": MODEL_DIR,
}
with open(RES_DIR / "model_metrics.json", "w") as f:
    json.dump(report, f, indent=2)
log("saved docs/results/model_metrics.json")
release(cached)
spark.stop()
