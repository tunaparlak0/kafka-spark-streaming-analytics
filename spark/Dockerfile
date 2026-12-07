FROM apache/spark:4.0.1-python3

USER root

# numpy/pandas are needed by MLlib, matplotlib for the EDA figures
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.3.3 pyarrow==21.0.0 matplotlib==3.10.7

COPY conf/spark-defaults.conf /opt/spark/conf/spark-defaults.conf

# Resolve the Kafka connector and PostgreSQL JDBC driver once at build time,
# so containers start without downloading anything.
RUN mkdir -p /opt/spark/ivy && \
    echo "print('jars resolved')" > /tmp/noop.py && \
    /opt/spark/bin/spark-submit /tmp/noop.py && \
    rm /tmp/noop.py

# The container runs as the host user (see docker-compose.yml) so that files
# written to mounted folders belong to that user; make shared paths writable.
# Hadoop needs a passwd entry for the running uid.
RUN groupadd -g 1000 app && useradd -u 1000 -g 1000 -M -d /tmp -s /bin/bash app && \
    mkdir -p /app /models /data /docs && \
    chmod -R a+rwX /opt/spark/ivy /app /models /data /docs

ENV HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
