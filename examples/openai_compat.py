"""Use the official OpenAI SDK against Lares' compatible endpoint.

Start a server (the deterministic gateway is enough to try it) with a model
mapping, create a conversation, then run this script:

    LARES_OPENAI_MODELS='{"companion": "char_..."}' python3 -m lares serve
    python3 examples/openai_compat.py conv_...

The endpoint is a facade over the native chat turn: the character's persona,
the conversation's stored history, memory retrieval, safety screening and
citations are the same as ``POST /v1/conversations/{id}/messages``.
"""

import os
import sys

from openai import OpenAI

BASE_URL = os.getenv("LARES_BASE_URL", "http://127.0.0.1:8787") + "/v1"
MODEL = os.getenv("LARES_OPENAI_MODEL", "companion")


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: openai_compat.py <conversation_id>", file=sys.stderr)
        return 2
    conversation_id = sys.argv[1]
    client = OpenAI(base_url=BASE_URL, api_key=os.getenv("LARES_TOKEN", "lares-local"))

    completion = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "What do you remember about me?"}],
        metadata={"conversation_id": conversation_id},
    )
    message = completion.choices[0].message
    print(message.content)
    # Lares adds the turn id and the relics the reply actually cited.
    lares = getattr(completion, "lares", None) or {}
    print("turn:", lares.get("turn_id"))
    for citation in lares.get("citations") or []:
        print("citation:", citation["text"])

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": "Tell me about the ledger."}],
        metadata={"conversation_id": conversation_id},
        stream=True,
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
