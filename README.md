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
               -> Spark Structured Streaming (micro-batch every 10 s)
                  parse JSON -> saved MLlib PipelineModel -> foreachBatch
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

- Dashboard: <http://localhost:3000> (opens without login; `admin`/`admin` to edit)
- Spark UI of the streaming job: <http://localhost:4040> → *Structured Streaming* tab
  (input rate, processing time per micro-batch)
- Console output with predictions per micro-batch: `docker compose logs -f streaming`
- Producer progress: `docker compose logs -f producer`

The producer settings are in `docker-compose.yml`: `RATE` (messages per
second, default 20, so all 154,507 flights of 2023 take about 2 hours),
`START_DATE` (default `2023-01-01`) and `MAX_ROWS`.

Each message also carries the actual outcome of the flight (`ARR_DELAY`,
`CANCELLED`, `DIVERTED`). The model never uses these columns: they are stored
next to the prediction so the dashboard can compare the predictions with what
really happened.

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
must report 0 differing predictions; works while the stream is running):

```bash
docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/verify_stream.py
```

When the whole of 2023 has been replayed, the streamed flights are exactly the
offline test set, so the live metrics must equal the test metrics in
`docs/results/model_metrics.json` (151,476 flights, precision 0.315, recall
0.597, F1 0.412, accuracy 0.622):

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

1. applies the saved `PipelineModel` (the same pre-processing as in training),
2. appends the predictions to the `predictions` table and one row with the
   batch size and processing time to `batch_metrics`.

- **Exactly-once output:** progress is checkpointed in `data/output/checkpoints/`.
  After a crash Spark replays the unfinished micro-batch with the same batch id,
  and the job deletes that batch's rows before writing it again, so no flight is
  stored twice.
- **Trigger interval 10 s:** one micro-batch takes about 3–5 s, most of it
  spent shipping the 100-tree Random Forest to the tasks (25.3 MiB of serialized
  trees; the saved model is 7.9 MB of compressed Parquet on disk), so the time
  hardly depends on the batch size. The job therefore collects each batch's
  predictions once instead of running several Spark jobs over the model.
- The end-to-end latency (producer → prediction) is about 5 s.

## Live dashboard

`grafana/provisioning/` adds the PostgreSQL data source and
`grafana/dashboards/flight_delay.json` the dashboard, so it appears without any
manual setup. Panels: flights processed and per minute, predicted vs. actual
delay rate, cancellations, latency, live precision/recall/F1/accuracy, origin
airports with the highest predicted risk, micro-batch processing time and the
latest high-risk flights.

## Machine learning

- **Label:** arrival delay > 15 minutes (17.7% of flights).
- **Inputs:** only information known before departure: airline, origin,
  destination, flight date, scheduled departure/arrival time, distance and
  scheduled duration. Columns known only after departure (`DEP_DELAY`,
  `TAXI_OUT`, ...) are excluded to avoid data leakage.
- **Split by time:** 2019-2022 for training (Jul-Dec 2022 used to compare
  models), 2023 as the held-out test set that is also streamed.
- **Historical delay rates:** delay rate of the origin, destination, route,
  airline at origin and origin at departure hour (target encoding, smoothed).
  To avoid leakage they are computed only from training rows, and training
  rows get out-of-fold values (5 folds) so a flight's own label never feeds
  its own feature. Unseen groups get the overall training delay rate.
- **Pipeline:** date/time features, median imputation, string indexing,
  delay-rate encoding, feature assembly and the classifier, saved as one Spark
  ML `PipelineModel` so streaming data gets the same pre-processing
  (checked with `spark/jobs/check_model_stream.py`).
- **Models compared:** Logistic Regression, Random Forest, Gradient-Boosted
  Trees, with class weights for the imbalanced label.

| Test set: 2023 (151,476 flights)        | AUC   | AUC-PR | Recall | Precision | F1    |
|-----------------------------------------|-------|--------|--------|-----------|-------|
| v1: Logistic Regression, no delay rates | 0.646 | 0.337  | 0.657  | 0.296     | 0.408 |
| v2: Random Forest with delay rates      | 0.657 | 0.351  | 0.597  | 0.315     | 0.412 |

Train vs. test AUC of the v2 model: 0.687 vs. 0.657. Full results are in
[`docs/results/model_metrics.json`](docs/results/model_metrics.json)
(v1: `model_metrics_v1_baseline.json`).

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
