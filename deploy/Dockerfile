# Container for running the daily pipeline + briefing as a Cloud Run Job.
# Build from the repository root:  docker build -f deploy/Dockerfile -t riskpipe .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RISKPIPE_HOME=/app

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[genai,bigquery]"

COPY config ./config
COPY docs/methodology ./docs/methodology

# Run as an unprivileged user.
RUN useradd --create-home riskpipe && chown -R riskpipe /app
USER riskpipe

# Daily job: refresh data, recompute risk + backtests, export to BigQuery (if configured),
# then publish the guarded briefing to stdout (-> Cloud Logging).
ENTRYPOINT ["sh", "-c", "riskpipe run --refresh --no-charts && riskpipe brief"]
