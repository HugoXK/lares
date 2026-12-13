# Telegram bot example

A stdlib-only webhook that gives a Lares character a Telegram chat. It verifies
Telegram's shared secret before reading an update, keeps one Lares conversation
per chat in memory, and splits long replies below Telegram's limit.

## Run it

```bash
python3 -m lares serve --port 8787
cp examples/telegram_bot/.env.example .env   # fill in the three values
set -a; . ./.env; set +a
python3 -m examples.telegram_bot.main --port 8080
```

Telegram only calls an HTTPS URL, so put the example behind a TLS proxy and
register the public URL with the same secret:

```bash
curl -fsS "https://api.telegram.org/bot${TELEGRAM_BOT_TOKEN}/setWebhook" \
  -H 'Content-Type: application/json' \
  -d "{\"url\":\"https://bot.example.com/webhook\",\"secret_token\":\"${TELEGRAM_WEBHOOK_SECRET}\"}"
```

`TELEGRAM_WEBHOOK_SECRET` is compared with `X-Telegram-Bot-Api-Secret-Token`
using `hmac.compare_digest`; a missing or wrong header gets `403` and no Lares
call is made. A failed send is a `502` so Telegram redelivers it.

## What it does

- `POST /webhook` accepts a Telegram update.
- The first message in a chat creates a Lares conversation for `LARES_CHARACTER`.
- Later messages reuse it (in memory only; a restart starts fresh).
- A redelivered `update_id` re-sends the cached reply, never a second turn.
- The reply is sent back with `sendMessage`, one message per chunk.

The module imports only the standard library and `examples.common.client`, so
you can copy `examples/common/client.py` into your project and delete the rest
of this repository. This is an example: it keeps state in one process, has no
database, and binds to `127.0.0.1` by default. Run one replica behind TLS.
