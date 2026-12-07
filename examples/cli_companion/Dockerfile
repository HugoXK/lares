FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LARES_BASE_URL=http://host.docker.internal:8787

RUN useradd --create-home --uid 10001 companion
WORKDIR /app
COPY examples ./examples
USER companion

ENTRYPOINT ["python", "-m", "examples.cli_companion.main"]
