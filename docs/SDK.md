# Python SDK

`sdks/python` is a generated, standard-library-only Python client for the
checked-in OpenAPI contract. It supports Python 3.11+ and adds no runtime
dependency to `lares`.

The SDK is generated, not hand-written. Change `lares/openapi.json`, then run:

```bash
python3 scripts/gen_sdk.py
```

The generator writes:

| Path | Contents |
| --- | --- |
| `sdks/python/lares_sdk/__init__.py` | public exports |
| `sdks/python/lares_sdk/_models.py` | one dataclass per component schema |
| `sdks/python/lares_sdk/client.py` | `LaresClient`, `HttpTransport`, SSE parsing |
| `sdks/python/lares_sdk/errors.py` | typed error hierarchy |
| `sdks/python/OPERATIONS.md` | generated method -> HTTP operation map |

Every generated file starts with the spec version and the SHA-256 of
`lares/openapi.json`. The spec has no `operationId`s, so method names come from
the HTTP method and path (`POST /v1/characters` becomes
`post_characters`; `{characterId}` becomes `by_character_id`).

## Use it

Add the checkout to `PYTHONPATH`, or install the directory with your packaging
tool. The package itself has no dependencies.

```bash
export PYTHONPATH="$PWD/sdks/python:$PYTHONPATH"
```

```python
from lares_sdk import LaresClient

client = LaresClient("http://127.0.0.1:8787", token="dev-secret")

health = client.get_health()
character = client.post_characters(
    body={"name": "Aurelia", "description": "A quiet archivist."}
)
conversation = client.post_conversations(
    body={"character_id": character["id"]}
)
reply = client.post_conversations_by_conversation_id_messages(
    conversation["id"], {"text": "What do I keep by the window?"}
)
print(reply["reply"])
```

Path parameters are positional; a request body is the next positional
argument when the operation has one; query parameters are keyword-only. The
generated `OPERATIONS.md` is the authoritative list of names and signatures.

`get_metrics()` returns the Prometheus exposition as `str`. JSON responses are
decoded to Python values, an empty body returns `None`, and other content types
return decoded text.

## Models

`_models.py` exposes one `@dataclass(kw_only=True)` per schema in
`components.schemas`, with `from_dict()` and `to_dict()`:

```python
from lares_sdk import CharacterInput

payload = CharacterInput(name="Aurelia", canon=["Keeps a notebook."])
data = payload.to_dict()
round_trip = CharacterInput.from_dict(data)
```

`from_dict()` rejects a payload missing a required field, and enforces the
`CharacterInput` one-of (`name` or `card`) instead of silently accepting an
empty character. Generated request methods accept ordinary mappings, so the
models are optional convenience, not a validation boundary.

## Pagination

`paginate()` walks the `next_cursor` contract from `lares/pagination.py`:

```python
for character in client.paginate(client.get_characters, limit=50):
    print(character["id"])
```

The cursor is opaque and must be passed back unchanged. Pagination refuses to
loop forever: `max_pages` (client default 100) raises `LaresPaginationError`,
as does a response without `items`, a non-list `items`, a repeated cursor, or a
non-string cursor.

## Retries

Only idempotent methods are retried: `GET`, `HEAD`, `PUT`, and `DELETE`.
`POST` and `PATCH` are never retried, so a create cannot be duplicated by a
transport hiccup. A retryable response is a connection failure, `408`, `425`,
`429`, or any `5xx`.

- `Retry-After` is honoured when present (seconds or an HTTP date).
- Otherwise the delay is `min(backoff_cap, backoff_base * 2 ** (attempt - 1))`
  multiplied by a jitter factor in `[0.5, 1.0)`.
- After `max_attempts`, the typed error is raised.
- `sleep` and `rand` are injectable for deterministic tests.

## Streaming

`iter_chat()` parses server-sent events from an iterable of lines and resumes
without duplicate chunks:

```python
import urllib.request
from lares_sdk import iter_chat

request = urllib.request.Request(
    f"{base_url}/v1/conversations/{conversation_id}/messages?stream=1",
    data=b'{"text": "Tell me a story."}',
    headers={
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    },
    method="POST",
)
with urllib.request.urlopen(request) as response:
    for event in iter_chat(response, last_event_id=last_seen_id):
        last_seen_id = event["id"]
        if event["event"] == "chunk":
            print(event["data"], end="", flush=True)
```

It handles `data:` frames, multi-line `data:` values, `[DONE]`, comments,
CRLF, and `Last-Event-ID` resume. The event shape is
`{"event": str, "data": Any, "id": Optional[str]}`. The parser is deliberately
transport-agnostic; wiring it to a generated streaming method lands with the
streaming endpoint card, so the checked-in SDK does not yet expose a
one-call `stream_chat()`.

## Errors

`LaresApiError` carries `status`, `code`, `message`, `request_id`, `retryable`,
response `headers`, the request `headers`, and the parsed `payload`. Its
`repr()` redacts `Authorization`, `Proxy-Authorization`, `X-Api-Key`, `Cookie`,
and `Set-Cookie` values as `<redacted>`.

```python
from lares_sdk import LaresApiError

try:
    client.get_characters_by_character_id("lar_missing")
except LaresApiError as error:
    print(error.status, error.code, error.request_id)
    if error.retryable:
        ...
```

`LaresConnectionError` means the request never reached the server.
`LaresProtocolError` means a body could not be decoded.
`LaresPaginationError` means the listing contract was violated.

## Drift check

`sdks/python` is committed, and CI fails if it does not match the spec:

```bash
python3 scripts/gen_sdk.py --check
```

It exits `0` when every generated file is byte-identical, `1` when a file is
missing or stale (including a hand edit), and `2` when the spec or the
generator invocation is invalid. The failure names each missing/stale file and
prints the current spec version and SHA-256. CI runs the check in the `sdk` job
on Python 3.12, and `make sdk-check` runs the same command locally.

The route check is bidirectional: every path handled by `Service.dispatch`
must be documented, and every documented path must be served. `/metrics` and
`/v1/webhooks/{provider}` are excluded as server-only transport routes.

## Tests

```bash
python3 -m unittest tests.test_sdk_generation tests.test_sdk_models \
  tests.test_sdk_stream tests.test_sdk_client tests.test_sdk_contract -v
```

The contract suite calls all generated operations against `App.dispatch` in
process, except `get_metrics`, which is server-only and exercised through
`LaresServer`. It also starts one real `python -m lares serve` subprocess and
makes real HTTP calls through `HttpTransport`, so the default transport is not
a mock.

## Deferred

- The TypeScript SDK and its drift check.
- PyPI publishing and release automation.
- `Idempotency-Key` client passthrough: the HTTP server already binds a
  request key to its method, path and body and replays the stored non-streaming
  response, but the generated client does not send the header yet.
- A generated one-call streaming method. `iter_chat()` is present and tested.
- GraphQL.
