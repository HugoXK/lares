FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    LARES_HOST=0.0.0.0 \
    LARES_PORT=8787 \
    LARES_DATABASE_URL=sqlite:////data/lares.db

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY lares ./lares
RUN python -m pip install --upgrade pip && python -m pip install .

RUN useradd --create-home --uid 10001 lares \
    && mkdir -p /data \
    && chown -R lares:lares /app /data

USER lares

VOLUME ["/data"]
EXPOSE 8787

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8787/health', timeout=2)"

CMD ["lares", "serve"]
