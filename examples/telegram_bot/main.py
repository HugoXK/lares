"""A standard-library-only Telegram webhook for one Lares character.

    python3 -m lares serve --port 8787
    TELEGRAM_BOT_TOKEN=... TELEGRAM_WEBHOOK_SECRET=... LARES_CHARACTER=lar_... \
    python3 -m examples.telegram_bot.main --port 8080

It verifies Telegram's secret in constant time, keeps one conversation per chat,
splits replies below 4096 characters, and imports no ``lares`` or third-party code.
"""

import argparse
import hmac
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, List, Mapping, Optional

from examples.common.client import LaresClient, LaresError

SECRET_HEADER = "X-Telegram-Bot-Api-Secret-Token"
MAX_BODY = 64 * 1024
SAFE_CHUNK = 3900
Send = Callable[[int, str], None]


def split_message(text: str, limit: int = SAFE_CHUNK) -> List[str]:
    remaining, chunks = str(text or ""), []
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut])
        remaining = remaining[cut:].lstrip("\n")
    return chunks + ([remaining] if remaining else [])


def send_message(token: str, chat_id: int, text: str) -> None:
    request = urllib.request.Request(
        "https://api.telegram.org/bot{}/sendMessage".format(token),
        data=json.dumps(
            {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10.0) as response:
            answer: Any = json.loads(response.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as error:
        answer = {"ok": False, "description": error.read().decode("utf-8", "replace")}
    except urllib.error.URLError as error:
        answer = {"ok": False, "description": str(error.reason)}
    if not isinstance(answer, dict) or not answer.get("ok"):
        raise RuntimeError("telegram sendMessage failed: {}".format(answer))


class TelegramWebhook:
    """Authenticate one update, ask Lares, and hand the reply to ``send``."""

    def __init__(self, client: LaresClient, character_id: str, secret: str, send: Send) -> None:
        if not secret or not character_id:
            raise ValueError("a secret and a character id are required")
        self.client, self.character_id, self.secret, self.send = (
            client,
            character_id,
            secret,
            send,
        )
        self._conversations: Dict[int, str] = {}
        self._replies: Dict[int, Any] = {}

    @staticmethod
    def _header(headers: Mapping[str, Any], name: str) -> str:
        for key, value in headers.items():
            if str(key).lower() == name.lower():
                return str(value)
        return ""

    def _authorized(self, headers: Mapping[str, Any]) -> bool:
        supplied = self._header(headers, SECRET_HEADER)
        return bool(supplied) and hmac.compare_digest(supplied, self.secret)

    def _conversation(self, chat_id: int) -> str:
        if chat_id not in self._conversations:
            created = self.client.create_conversation(self.character_id)
            self._conversations[chat_id] = str(created["id"])
        return self._conversations[chat_id]

    def handle(
        self, headers: Mapping[str, Any], body: bytes
    ) -> tuple[int, Dict[str, Any]]:
        if not self._authorized(headers):
            return 403, {"ok": False, "error": "forbidden"}
        if len(body) > MAX_BODY:
            return 413, {"ok": False, "error": "payload_too_large"}
        try:
            update = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return 400, {"ok": False, "error": "invalid_json"}
        message = update.get("message") if isinstance(update, dict) else None
        message = message or (update.get("edited_message") if isinstance(update, dict) else None)
        chat = message.get("chat") if isinstance(message, dict) else None
        chat_id = chat.get("id") if isinstance(chat, dict) else None
        text = message.get("text") if isinstance(message, dict) else None
        if not isinstance(chat_id, int) or not isinstance(text, str) or not text.strip():
            return 200, {"ok": True, "ignored": True}
        update_id = update.get("update_id")
        if isinstance(update_id, int) and update_id in self._replies:
            chat_id, chunks = self._replies[update_id]
        else:
            try:
                conversation = self._conversation(chat_id)
                reply = str(self.client.post_message(conversation, text).get("reply") or "")
            except LaresError as error:
                return 502, {"ok": False, "error": "lares", "status": error.status}
            chunks = split_message(reply)
            if isinstance(update_id, int):
                self._replies[update_id] = (chat_id, chunks)
                if len(self._replies) > 256:
                    self._replies.pop(next(iter(self._replies)))
        try:
            for chunk in chunks:
                self.send(chat_id, chunk)
        except RuntimeError as error:
            return 502, {"ok": False, "error": "telegram", "detail": str(error)}
        return 200, {"ok": True}


def make_handler(webhook: TelegramWebhook) -> type:
    """Build the request handler around one webhook instance."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if self.path.split("?", 1)[0] != "/webhook":
                self._reply(404, {"ok": False, "error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY:
                self._reply(413, {"ok": False, "error": "payload_too_large"})
                return
            status, payload = webhook.handle(
                self.headers, self.rfile.read(length) if length > 0 else b""
            )
            self._reply(status, payload)

        def _reply(self, status: int, payload: Dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            # Never log headers or bodies: the header carries the shared secret.
            sys.stderr.write("telegram webhook: {} {}\n".format(self.command, self.path))

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Serve a Telegram webhook for one Lares character."
    )
    parser.add_argument("--base-url", default=os.getenv("LARES_BASE_URL", "http://127.0.0.1:8787"))
    parser.add_argument("--api-key", default=os.getenv("LARES_API_KEY"))
    parser.add_argument("--character", default=os.getenv("LARES_CHARACTER"))
    parser.add_argument("--secret", default=os.getenv("TELEGRAM_WEBHOOK_SECRET"))
    parser.add_argument("--bot-token", default=os.getenv("TELEGRAM_BOT_TOKEN"))
    parser.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8080")))
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    missing = [
        name
        for name, value in (
            ("--character", args.character), ("--secret", args.secret),
            ("--bot-token", args.bot_token),
        ) if not value
    ]
    if missing:
        print("error: {} required".format(", ".join(missing)), file=sys.stderr)
        return 2
    webhook = TelegramWebhook(
        LaresClient(args.base_url, api_key=args.api_key),
        args.character,
        args.secret,
        lambda chat_id, text: send_message(args.bot_token, chat_id, text),
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(webhook))
    print("telegram webhook listening on http://{}:{}/webhook".format(
        args.host, server.server_port))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
