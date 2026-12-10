# Real-Time Flight Delay Prediction

Semester project for Data Analytics: an end-to-end streaming analytics system
built with Apache Kafka, Apache Spark Structured Streaming, Spark MLlib and a
live dashboard.

**Scenario:** US domestic flights are streamed one by one. For each flight, a
model trained on historical data predicts whether it will arrive more than
15 minutes late, and the results appear on a live dashboard.

**Dataset:** [Flight Delay and Cancellation Dataset (2019-2023)](https://www.kaggle.com/datasets/patrickzel/flight-delay-and-cancellation-dataset-2019-2023),
US DOT Bureau of Transportation Statistics. A 1,000,000-row random sample
(seed 42) of the 3M-row file is used.

## Architecture

```
flights_1m.csv -> producer -> Kafka topic "flights" (3 partitions, key = origin airport)
               -> Spark Structured Streaming (micro-batch every 10 s, foreachBatch)
                  parse JSON -> live airport features -> saved MLlib PipelineModel
               -> PostgreSQL (predictions, batch_metrics)
               -> Grafana dashboard (refresh every 5 s)
```

| Service         | Image                      | Port | Role                                                  |
|-----------------|----------------------------|------|-------------------------------------------------------|
| kafka           | apache/kafka:4.1.0 (KRaft) | 9094 | Message broker, no ZooKeeper                          |
| kafka-init      | apache/kafka:4.1.0         | –    | Creates the `flights` and `smoke-test` topics, exits  |
| postgres        | postgres:16                | 5432 | Stores predictions and micro-batch timings            |
| producer        | python:3.12-slim + confluent-kafka | – | Replays the 2023 flights into Kafka (20 msg/s) |
| spark-streaming | apache/spark:4.0.1-python3 | 4040 | Streaming job + MLlib model; Spark UI on 4040         |
| spark           | apache/spark:4.0.1-python3 | 4041 | Workbench for batch jobs (EDA, training, checks)      |
| grafana         | grafana/grafana-oss:12.4.3 | 3000 | Live dashboard, provisioned from `grafana/`           |

## Setup

1. Download the dataset from Kaggle and extract it into `data/raw/`.
2. Create the sample:

   ```bash
   python3 scripts/make_sample.py
   ```

3. Start the infrastructure (Docker Desktop must be running):

   ```bash
   docker compose up -d --build kafka postgres spark
   ```

4. Check the connections:

   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/smoke_test.py
   ```

5. Explore the data and train the model (figures go to `docs/figures/`,
   metrics to `docs/results/`, the model to `models/flight_delay_model/`).
   Skip this if `models/flight_delay_model/` already exists:

   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit --driver-memory 6g /app/jobs/eda.py
   docker compose exec spark /opt/spark/bin/spark-submit --master "local[8]" --driver-memory 10g /app/jobs/train_model.py
   ```

## Running the live system

```bash
docker compose up -d --build
```

This starts everything: the producer begins replaying the 2023 flights, the
streaming job predicts them and the dashboard shows the results.

- Dashboard: <http://localhost:3000> (opens without login; `admin`/`admin` to edit).
  If port 3000 is taken, start with e.g. `GRAFANA_PORT=3001 docker compose up -d`.
- Spark UI of the streaming job: <http://localhost:4040> → *Structured Streaming* tab
  (input rate, processing time per micro-batch)
- Console output with predictions per micro-batch: `docker compose logs -f streaming`
- Producer progress: `docker compose logs -f producer`

The producer settings are in `docker-compose.yml`: `RATE` (messages per
second, default 20, so all 154,507 flights of 2023 take about 2 hours; for a
fast replay start with e.g. `PRODUCER_RATE=250 docker compose up -d`),
`START_DATE` (default `2023-01-01`) and `MAX_ROWS`.

Each message also carries the actual outcome of the flight (`DEP_DELAY`,
`ARR_DELAY`, `CANCELLED`, `DIVERTED`). A flight's own outcome is never an input
of its own prediction: `ARR_DELAY` is stored next to the prediction so the
dashboard can compare the predictions with what really happened, and
`DEP_DELAY` only counts for later flights, once the departure has happened
(live airport features, see below).

**Restarts continue the replay.** Every message carries `SEQ`, the flight's
row number in the CSV. When the producer starts it reads the last message of
each partition and continues after the highest `SEQ`, and the streaming job
continues from its checkpoint. So `docker compose stop` / `start`, a repeated
`docker compose up -d` (with or without `--build`, which re-creates the
containers) or a crash never sends or stores a flight twice.

**Start a replay from scratch**, for example after changing `START_DATE` or
`MAX_ROWS` (empties the topic, the predictions and the streaming checkpoint):

```bash
docker compose down -v
rm -rf data/output/checkpoints
docker compose up -d --build
```

Stop everything with `docker compose down` (add `-v` to also delete the Kafka,
PostgreSQL and Grafana data).

**Before a live demo:** the dashboard shows the last 15 minutes. Once the
producer has sent all of 2023 and stopped, the panels become empty after 15
minutes; either start a replay from scratch (above) shortly before the demo or
choose a longer time range in Grafana.

## Checking the system

Messages in Kafka (sum of the three partitions) and flights stored by Spark;
the stored count trails Kafka by at most one micro-batch, and `duplicates`
must be 0:

```bash
docker compose exec kafka /opt/kafka/bin/kafka-get-offsets.sh --bootstrap-server localhost:9092 --topic flights
docker compose exec postgres psql -U spark -d analytics -c "SELECT count(*) AS stored, count(*) - count(DISTINCT seq) AS duplicates FROM predictions;"
```

Compare every stored live prediction with a batch run of the same model (it
must report 0 differing live features and predictions; works while the stream
is running):

```bash
docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/verify_stream.py
```

When the whole of 2023 has been replayed, the streamed flights are exactly the
offline test set, so the live metrics must equal the test metrics in
`docs/results/model_metrics.json` (151,476 flights, precision 0.318, recall
0.645, F1 0.426, accuracy 0.614); `verify_stream.py` checks this too, or by hand:

```bash
docker compose exec postgres psql -U spark -d analytics -c "
  WITH c AS (SELECT count(*) AS n,
                    sum(CASE WHEN prediction = 1 AND actual_delayed = 1 THEN 1 ELSE 0 END)::float AS tp,
                    sum(prediction)::float AS pp, sum(actual_delayed)::float AS ap,
                    avg(CASE WHEN prediction = actual_delayed THEN 1.0 ELSE 0.0 END) AS acc
             FROM predictions WHERE actual_delayed IS NOT NULL)
  SELECT n, round((tp / pp)::numeric, 3) AS precision, round((tp / ap)::numeric, 3) AS recall,
         round((2 * tp / (pp + ap))::numeric, 3) AS f1, round(acc::numeric, 3) AS accuracy FROM c;"
```

## Streaming job

`spark/jobs/stream_predict.py` reads the topic with `readStream`, parses the
JSON into typed columns and, for every micro-batch (`foreachBatch`):

1. computes the live airport features with the same code as training
   (`features.py`), from the flights of this batch and of the earlier batches,
   which it reads back from the `predictions` table (last 3 flight days),
2. applies the saved `PipelineModel` (the same pre-processing as in training),
3. appends the predictions (with the live features) to the `predictions` table
   and one row with the batch size and processing time to `batch_metrics`.

- **Live features equal the training ones:** the CSV is sorted by date and
  scheduled departure, the producer sends it in that order and Kafka partitions
  by origin airport. A departure only counts for a flight if it happened before
  the prediction time, so it comes from a flight scheduled earlier at the same
  airport: earlier in the same partition, hence already read. `verify_stream.py`
  confirms that every streamed feature value equals the batch computation.

- **Exactly-once output:** progress is checkpointed in `data/output/checkpoints/`.
  After a crash Spark replays the unfinished micro-batch with the same batch id,
  and the job deletes that batch's rows before writing it again, so no flight is
  stored twice.
- **Trigger interval 10 s:** at 20 messages per second a micro-batch holds
  about 200 flights and takes about 2.2 s (live features included); while
  catching up with 2,000 flights it takes about 3.1 s (median). The time hardly
  depends on the batch size because every Spark job ships the model to the
  tasks, so the job collects each batch's predictions once instead of running
  several Spark jobs over the model. The v3 model (100 trees of depth 6) is
  1.2 MB on disk; the v2 Random Forest (100 trees of depth 12) was 7.9 MB on
  disk and 25.3 MiB serialized, and took 3–5 s per batch.
- The end-to-end latency (producer → prediction) is about 5 s on average and
  at most about 10 s (one trigger interval).

## Live dashboard

`grafana/provisioning/` adds the PostgreSQL data source and
`grafana/dashboards/flight_delay.json` the dashboard, so it appears without any
manual setup. Panels: flights processed and per minute, predicted vs. actual
delay rate, cancellations, latency, live precision/recall/F1/accuracy, origin
airports with the highest predicted risk, micro-batch processing time, the live
state of the busiest airports (share of late departures in the last 3 hours)
and the latest high-risk flights.

## Machine learning

- **Label:** arrival delay > 15 minutes (17.7% of flights).
- **Prediction time:** one hour before the scheduled departure.
- **Inputs:** only information known at that time: airline, origin,
  destination, flight date, scheduled departure/arrival time, distance,
  scheduled duration, and the departures that have already happened at the
  origin airport (live airport features). The flight's own `DEP_DELAY`,
  `TAXI_OUT`, ... are only known after it has left and are excluded to avoid
  data leakage.
- **Split by time:** 2019-2022 for training (Jul-Dec 2022 used to compare
  models and features), 2023 as the held-out test set that is also streamed.
- **Live airport features** (`spark/jobs/features.py`, shared by training, the
  streaming job and the checks): for the 3 hours and the 24 hours before the
  prediction time, the number of departures from the origin airport, their mean
  departure delay and the share that left more than 15 minutes late. Only
  departures that had already happened count. Test flights count only 2023
  departures, exactly like the stream, which starts empty on 2023-01-01.
  Arrivals are left out: they come from other Kafka partitions, so the stream
  could not guarantee to have read them in time.
- **Historical delay rates:** delay rate of the origin, destination, route,
  airline at origin, origin at departure hour, destination at arrival hour and
  airline at departure hour (target encoding, smoothed). To avoid leakage they
  are computed only from training rows, and training rows get out-of-fold
  values (5 folds) so a flight's own label never feeds its own feature. Unseen
  groups get the overall training delay rate.
- **Pipeline:** date/time features, median imputation, string indexing,
  delay-rate encoding, feature assembly and the classifier, saved as one Spark
  ML `PipelineModel` so streaming data gets the same pre-processing
  (checked with `spark/jobs/check_model_stream.py` and, end to end, with
  `verify_stream.py`).
- **Models compared:** Logistic Regression, Random Forest, Gradient-Boosted
  Trees, with class weights for the imbalanced label. The best one on the
  validation period (by AUC) is refit on 2019-2022. Its decision threshold is
  the one with the highest F1 on the validation period (0.51) and is stored in
  the model, so the stream uses it too.

**Feature selection** (`spark/jobs/feature_experiments.py`, Random Forest,
validation period; results in `docs/results/feature_experiments.json`):

| Variant                                              | Validation AUC | AUC-PR | Used |
|------------------------------------------------------|----------------|--------|------|
| v2 features                                          | 0.652          | 0.317  |      |
| + destination × hour, airline × hour delay rates     | 0.654          | 0.321  | yes  |
| + month delay rates, calendar/holiday features, without 2020 | 0.654–0.656 | 0.319–0.320 | no |
| + live airport features                              | **0.665**      | **0.343** | yes |

A repeated run of the same variant differs by 0.0002 AUC, so the month,
calendar and 2020 variants (+0.001 at most) are noise and were not used.

| Test set: 2023 (151,476 flights)        | AUC   | AUC-PR | Recall | Precision | F1    | Accuracy |
|-----------------------------------------|-------|--------|--------|-----------|-------|----------|
| v1: Logistic Regression, no delay rates | 0.646 | 0.337  | 0.657  | 0.296     | 0.408 | 0.577    |
| v2: Random Forest with delay rates      | 0.657 | 0.351  | 0.597  | 0.315     | 0.412 | 0.622    |
| **v3: GBT with live airport features**  | **0.671** | **0.378** | **0.645** | **0.318** | **0.426** | 0.614 |

Always predicting "on time" reaches 0.778 accuracy, because only 22% of the
2023 flights were late; the model trades accuracy for finding 65% of the late
flights. Raising the threshold to 0.8 would only match the always-on-time
accuracy on the validation period (0.80) while finding just 8% of them.

Train vs. test AUC of the v3 model: 0.707 vs. 0.671. Full results are in
[`docs/results/model_metrics.json`](docs/results/model_metrics.json)
(earlier versions: `model_metrics_v2.json`, `model_metrics_v1_baseline.json`).

## Project layout

```
data/raw/            original dataset (not committed)
data/processed/      1M-row sample (not committed)
data/output/         streaming checkpoints (not committed)
scripts/             data preparation
producer/            Kafka producer (replays the CSV) and its Dockerfile
spark/               Spark image, config and jobs (batch + streaming)
grafana/             dashboard and data source provisioning
models/              trained MLlib pipeline (not committed)
docs/figures/        EDA figures
docs/results/        EDA statistics and model metrics (JSON)
docker-compose.yml
```
