FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8080

RUN useradd --create-home --uid 10001 telegram
WORKDIR /app
COPY examples ./examples
USER telegram

EXPOSE 8080
ENTRYPOINT ["python", "-m", "examples.telegram_bot.main"]
