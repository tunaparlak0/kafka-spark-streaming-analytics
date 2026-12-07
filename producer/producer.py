"""Replay flights from the CSV into Kafka, one JSON message per flight.

Run (started automatically by docker compose as the `producer` service):
    python producer.py [--rate 20] [--start-date 2023-01-01] [--max-rows 0]

The CSV is sorted by flight date and scheduled departure time, so flights are
sent in the order they were scheduled. Only flights from --start-date on are
sent: by default the 2023 flights, which the model never saw in training.

Each message holds the schedule of the flight (what the model uses) and its
actual outcome (DEP_DELAY, ARR_DELAY, CANCELLED, DIVERTED). The outcome is never
used as a model input; Spark stores it next to the prediction so the dashboard
can show live how good the predictions are.

The message key is the origin airport, so flights from the same airport always
go to the same partition and keep their order.
"""
import argparse
import csv
import json
import os
import signal
import time

from confluent_kafka import KafkaException, Producer

TEXT = ["FL_DATE", "AIRLINE", "AIRLINE_CODE", "ORIGIN", "ORIGIN_CITY", "DEST", "DEST_CITY"]
INTEGER = ["FL_NUMBER", "CRS_DEP_TIME", "CRS_ARR_TIME"]
DECIMAL = ["CRS_ELAPSED_TIME", "DISTANCE", "DEP_DELAY", "ARR_DELAY", "CANCELLED", "DIVERTED"]

stop = False


def on_signal(signum, _frame):
    global stop
    stop = True
    print(f"signal {signum} received, stopping after flushing", flush=True)


def to_message(row: dict) -> dict:
    msg = {c: row[c] or None for c in TEXT}
    msg.update({c: int(row[c]) if row[c] else None for c in INTEGER})
    msg.update({c: float(row[c]) if row[c] else None for c in DECIMAL})
    return msg


def main() -> None:
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--file", default=env("DATA_FILE", "data/processed/flights_1m.csv"))
    ap.add_argument("--bootstrap", default=env("KAFKA_BOOTSTRAP", "localhost:9094"))
    ap.add_argument("--topic", default=env("KAFKA_TOPIC", "flights"))
    ap.add_argument("--rate", type=float, default=float(env("RATE", "20")),
                    help="messages per second (0 = as fast as possible)")
    ap.add_argument("--start-date", default=env("START_DATE", "2023-01-01"))
    ap.add_argument("--max-rows", type=int, default=int(env("MAX_ROWS", "0")),
                    help="stop after this many messages (0 = no limit)")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    producer = Producer({
        "bootstrap.servers": args.bootstrap,
        "client.id": "flight-producer",
        "acks": "all",
        "enable.idempotence": True,   # no duplicates when the client retries
        "linger.ms": 20,
    })
    errors = 0

    def on_delivery(err, _msg):
        nonlocal errors
        if err is not None:
            errors += 1
            print(f"delivery failed: {err}", flush=True)

    print(f"sending flights from {args.start_date} in {args.file} to topic '{args.topic}' "
          f"at {args.bootstrap}, {args.rate or 'max'} msg/s", flush=True)
    sent = 0
    t0 = time.time()
    with open(args.file, newline="") as f:
        for row in csv.DictReader(f):
            if stop or (args.max_rows and sent >= args.max_rows):
                break
            if row["FL_DATE"] < args.start_date:
                continue
            msg = to_message(row)
            while True:
                try:
                    producer.produce(args.topic, key=msg["ORIGIN"], value=json.dumps(msg),
                                     on_delivery=on_delivery)
                    break
                except BufferError:          # local queue full: wait for deliveries
                    producer.poll(0.5)
            producer.poll(0)
            sent += 1
            if sent % 1000 == 0:
                elapsed = time.time() - t0
                print(f"{sent:,} sent, now at {msg['FL_DATE']}, {sent / elapsed:.1f} msg/s, "
                      f"{errors} errors", flush=True)
            if args.rate > 0:                 # keep a steady rate
                wait = t0 + sent / args.rate - time.time()
                if wait > 0:
                    time.sleep(wait)

    left = producer.flush(30)
    print(f"done: {sent:,} sent in {time.time() - t0:.0f}s, {errors} delivery errors, "
          f"{left} not confirmed", flush=True)
    if errors or left:
        raise KafkaException(f"{errors} delivery errors, {left} messages not confirmed")


if __name__ == "__main__":
    main()
