FROM apache/spark:4.0.1-python3

USER root

# numpy/pandas are needed by MLlib, matplotlib for the EDA figures
RUN pip install --no-cache-dir numpy==2.2.6 pandas==2.3.3 pyarrow==21.0.0 matplotlib==3.10.7

# Download the Kafka connector and PostgreSQL JDBC driver (with their
# dependencies) once at build time into /opt/spark/ivy/jars. spark-defaults.conf
# loads them from there with spark.jars, so jobs start without resolving or
# downloading anything.
RUN mkdir -p /opt/spark/ivy && \
    echo "print('jars resolved')" > /tmp/noop.py && \
    /opt/spark/bin/spark-submit --conf spark.jars.ivy=/opt/spark/ivy \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.0.1,org.postgresql:postgresql:42.7.8 \
        /tmp/noop.py && \
    rm /tmp/noop.py

# Spark settings and logging (warnings and errors only)
COPY conf/spark-defaults.conf conf/log4j2.properties /opt/spark/conf/

# The container runs as the host user (see docker-compose.yml) so that files
# written to mounted folders belong to that user; make shared paths writable.
# Hadoop needs a passwd entry for the running uid.
RUN groupadd -g 1000 app && useradd -u 1000 -g 1000 -M -d /tmp -s /bin/bash app && \
    mkdir -p /app /models /data /docs && \
    chmod -R a+rwX /opt/spark/ivy /app /models /data /docs

ENV HOME=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
