FROM python:3.12-slim

RUN pip install --no-cache-dir confluent-kafka==2.16.2

WORKDIR /app
COPY producer.py .

# -u: print progress immediately (no output buffering)
ENTRYPOINT ["python", "-u", "producer.py"]
