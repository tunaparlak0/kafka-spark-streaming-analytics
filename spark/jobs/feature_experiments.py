"""Compare feature variants on the validation period (Jul-Dec 2022).

Run (round "quick" = variants A-E, round "live" = live airport features):
    docker compose exec spark /opt/spark/bin/spark-submit --master "local[8]" --driver-memory 10g /app/jobs/feature_experiments.py live

Every variant trains the Random Forest of train_model.py on 2019 - Jun 2022 and
is scored on Jul-Dec 2022. The 2023 test set is not touched, so choosing the
final feature set here does not leak test information. Results are added to
docs/results/feature_experiments.json.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, replace

from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import train_model as tm

HOUR_GROUPS = ("DEST_HOUR", "AIRLINE_HOUR")
SEASON_GROUPS = ("ORIGIN_MONTH", "DEST_MONTH", "AIRLINE_MONTH")

v2 = tm.V2_FEATURES
hours = replace(v2, te_keys=v2.te_keys + HOUR_GROUPS)
season = replace(hours, te_keys=hours.te_keys + SEASON_GROUPS)
calendar = replace(season, calendar=True)
no_2020 = replace(calendar, skip_years=(2020,))
ROUNDS = {
    "quick": {
        "A: v2 features": v2,
        "B: + hour groups (dest x hour, airline x hour)": hours,
        "C: + season groups (origin/dest/airline x month)": season,
        "D: + calendar (day of month, distance to holiday)": calendar,
        "E: D without the 2020 (COVID) training rows": no_2020,
    },
    "live": {
        "B2: B again (second run, shows the run-to-run noise)": hours,
        "F: B + live airport features (departures in the last 3 h / 24 h)": replace(hours, live=True),
    },
}
RESULTS = tm.RES_DIR / "feature_experiments.json"


def main() -> None:
    variants = {k: v for r in (sys.argv[1:] or ROUNDS) for k, v in ROUNDS[r].items()}
    spark = SparkSession.builder.appName("feature-experiments").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    _, _, fit_all, val_part = tm.split(tm.load_data(spark))
    val_part = val_part.cache()
    tm.log(f"validation rows: {val_part.count():,}")

    saved = json.loads(RESULTS.read_text()) if RESULTS.exists() else {"variants": {}}
    out = saved["variants"]
    for i, (name, fs) in enumerate(variants.items()):
        tm.log(f"{name}: {fs}")
        t0 = time.time()
        fit_part = tm.prepare_training(fit_all, fs)
        model, train_pred, cols, cached = tm.fit_model("RandomForest", fit_part, fs)
        val_pred = model.transform(val_part).cache()
        m = tm.evaluate(val_pred)
        curve = tm.threshold_curve(val_pred)
        t_best = tm.best_threshold(curve)
        best = next(r for r in curve if r["threshold"] == t_best)
        train_auc = tm.evaluate(train_pred)["auc_roc"]

        if i == 0:
            # the threshold stored in a model must give exactly "p(delay) > t"
            clf = model.stages[-1]
            clf.setThresholds([1.0 - t_best, t_best])
            bad = (model.transform(val_part)
                   .filter((vector_to_array("probability")[1] > t_best).cast("double") != F.col("prediction"))
                   .count())
            tm.log(f"threshold check: {bad} predictions differ from p > {t_best}")
            assert bad == 0
            clf.clear(clf.thresholds)

        out[name] = {
            "feature_set": asdict(fs), "n_features": len(cols), "fit_rows": fit_part.count(),
            "auc_roc": m["auc_roc"], "auc_pr": m["auc_pr"],
            "f1_at_0.5": m["f1"], "accuracy_at_0.5": m["accuracy"],
            "best_threshold": t_best, "f1_at_best": best["f1"], "precision_at_best": best["precision"],
            "recall_at_best": best["recall"], "accuracy_at_best": best["accuracy"],
            "train_auc_roc": train_auc, "gap_auc": round(train_auc - m["auc_roc"], 4),
            "seconds": round(time.time() - t0),
        }
        tm.log(f"  {name}: AUC={m['auc_roc']:.4f} AUC-PR={m['auc_pr']:.4f} F1@0.5={m['f1']:.4f} | "
               f"best t={t_best:.2f} F1={best['f1']:.4f} acc={best['accuracy']:.4f} | "
               f"train AUC={train_auc:.4f} ({out[name]['seconds']}s)")
        val_pred.unpersist()
        tm.release(cached + [fit_part])
        with open(RESULTS, "w") as f:
            json.dump({"model": "RandomForest (same settings as train_model.py)",
                       "fit": "2019 - Jun 2022", "validation": "Jul - Dec 2022", "variants": out}, f, indent=2)
    tm.log("saved docs/results/feature_experiments.json")
    spark.stop()


if __name__ == "__main__":
    main()
