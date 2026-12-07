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
flights_1m.csv -> producer -> Kafka (topic "flights", 3 partitions)
               -> Spark Structured Streaming + MLlib model
               -> PostgreSQL -> live dashboard
```

| Service    | Image                      | Port | Role                                 |
|------------|----------------------------|------|--------------------------------------|
| kafka      | apache/kafka:4.1.0 (KRaft) | 9094 | Message broker, no ZooKeeper         |
| kafka-init | apache/kafka:4.1.0         | –    | Creates the `flights` topic, exits   |
| postgres   | postgres:16                | 5432 | Stores predictions                   |
| spark      | apache/spark:4.0.1-python3 | 4040 | Streaming + MLlib; Spark UI on 4040  |

## Setup

1. Download the dataset from Kaggle and extract it into `data/raw/`.
2. Create the sample:

   ```bash
   python3 scripts/make_sample.py
   ```

3. Start the services (Docker Desktop must be running):

   ```bash
   docker compose up -d --build
   ```

4. Check the connections:

   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit /app/jobs/smoke_test.py
   ```

5. Explore the data and train the model (figures go to `docs/figures/`,
   metrics to `docs/results/`, the model to `models/flight_delay_model/`):

   ```bash
   docker compose exec spark /opt/spark/bin/spark-submit --driver-memory 6g /app/jobs/eda.py
   docker compose exec spark /opt/spark/bin/spark-submit --master "local[8]" --driver-memory 10g /app/jobs/train_model.py
   ```

Stop everything with `docker compose down` (add `-v` to also delete Kafka and
PostgreSQL data).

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
scripts/             data preparation
spark/               Spark image, config and jobs
models/              trained MLlib pipeline (not committed)
docs/figures/        EDA figures
docs/results/        EDA statistics and model metrics (JSON)
docker-compose.yml
```
