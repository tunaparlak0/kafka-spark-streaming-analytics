FROM apache/spark:4.0.1-python3

USER root

# numpy/pandas are needed by MLlib and pandas-based helpers
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.3.3 pyarrow==21.0.0

COPY conf/spark-defaults.conf /opt/spark/conf/spark-defaults.conf

# Resolve the Kafka connector and PostgreSQL JDBC driver once at build time,
# so containers start without downloading anything.
RUN mkdir -p /opt/spark/ivy && \
    echo "print('jars resolved')" > /tmp/noop.py && \
    /opt/spark/bin/spark-submit /tmp/noop.py && \
    chown -R spark:spark /opt/spark/ivy && rm /tmp/noop.py

RUN mkdir -p /app /models /data && chown -R spark:spark /app /models /data

USER spark
WORKDIR /app
