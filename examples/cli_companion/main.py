"""A runnable CLI companion built on :mod:`examples.common.client`.

    python3 -m lares serve --port 8787
    python3 -m examples.cli_companion.main --character lar_... --stream

The companion keeps no local state: the conversation lives on the server.
"""

import argparse
import os
import sys
from typing import Optional

from examples.common.client import LaresClient, LaresError


class Companion:
    """One conversation plus the commands that act on it.

    ``handle`` returns the text to print (or ``"bye"`` to stop), so the smoke
    test drives the exact code an operator runs.
    """

    def __init__(
        self,
        client: LaresClient,
        character_id: str,
        *,
        stream: bool = False,
        conversation_id: Optional[str] = None,
    ) -> None:
        self.client = client
        self.character_id = character_id
        self.stream = stream
        self.conversation_id = conversation_id or client.create_conversation(
            character_id
        )["id"]

    def handle(self, line: str) -> str:
        text = line.strip()
        if not text:
            return ""
        if text in {"/quit", "/exit", "quit", "exit"}:
            return "bye"
        if text == "/help":
            return "/memory <q>, /branch, /rollback [turn], /quit"
        if text.startswith("/memory"):
            query = text[len("/memory"):].strip()
            relics = self.client.search_memories(self.character_id, query or None)
            if not relics:
                return "no relics matched"
            return "\n".join(
                "[{}] {}".format(r.get("scope") or "character", r.get("text") or "")
                for r in relics
            )
        if text == "/branch":
            child = self.client.branch(self.conversation_id)
            self.conversation_id = child["id"]
            return "branched to {} (branch {})".format(
                child["id"], child.get("branch_id", "?")
            )
        if text.startswith("/rollback"):
            argument = text[len("/rollback"):].strip()
            try:
                turn = int(argument) if argument else 0
            except ValueError:
                return "rollback needs a turn number"
            result = self.client.rollback(self.conversation_id, to_turn=turn)
            conversation = result.get("conversation") or {}
            return "rolled back to turn {} ({} relics tombstoned)".format(
                conversation.get("turn", turn),
                len(result.get("rolled_back") or []),
            )
        if self.stream:
            return "".join(
                self.client.stream_message(self.conversation_id, text)
            )
        return str(
            self.client.post_message(self.conversation_id, text).get("reply") or ""
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with one Lares companion from a terminal."
    )
    parser.add_argument(
        "--base-url", default=os.getenv("LARES_BASE_URL", "http://127.0.0.1:8787")
    )
    parser.add_argument("--api-key", default=os.getenv("LARES_API_KEY"))
    parser.add_argument("--character", default=os.getenv("LARES_CHARACTER"))
    parser.add_argument("--stream", action="store_true", help="stream the reply")
    return parser


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.character:
        print("error: --character (or LARES_CHARACTER) is required", file=sys.stderr)
        return 2
    client = LaresClient(args.base_url, api_key=args.api_key)
    try:
        companion = Companion(client, args.character, stream=args.stream)
    except LaresError as error:
        print("error: {}".format(error), file=sys.stderr)
        return 1
    print("talking to {} in {}".format(args.character, companion.conversation_id))
    print("type /help for commands")
    while True:
        try:
            line = input("{}> ".format(companion.conversation_id))
        except (EOFError, KeyboardInterrupt):
            print()
            break
        try:
            output = companion.handle(line)
        except LaresError as error:
            print("error: {}".format(error), file=sys.stderr)
            continue
        if output == "bye":
            break
        if output:
            print(output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
