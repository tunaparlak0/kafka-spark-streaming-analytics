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

Stop everything with `docker compose down` (add `-v` to also delete Kafka and
PostgreSQL data).

## Project layout

```
data/raw/            original dataset (not committed)
data/processed/      1M-row sample (not committed)
scripts/             data preparation
spark/               Spark image, config and jobs
models/              trained MLlib pipeline (not committed)
docker-compose.yml
```
