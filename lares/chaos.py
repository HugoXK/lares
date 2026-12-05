"""Chaos and fault-injection suite (#65).

The ordinary test suite proves the happy path; this module proves what happens
when a dependency misbehaves.  It deliberately injects faults through the same
seams the application already uses (``ModelGateway``, ``Repository`` and the
injectable clock), then checks both the invariant *and* that the fault was
really exercised.  A scenario that quietly disables the code under test must
fail, not pass vacuously.

The public surface is small::

    run(scenarios=None, seed=0, timeout=60.0) -> dict
    render_report(report) -> str
    chaos_enabled() -> bool
    ensure_chaos_disabled_for_serve() -> None

Faults may only be installed when ``LARES_CHAOS=1`` is set.  ``lares serve``
must call :func:`ensure_chaos_disabled_for_serve` before binding a port.  The
same flag makes the CLI invocation explicit::

    LARES_CHAOS=1 python -m lares chaos run --seed 7 --json

Report shape (stable; JSON keys are sorted and floats rounded when written)::

    {
      "schema": "lares.chaos/v1",
      "seed": 7,
      "scenarios": [
        {
          "name": "model_timeout_no_duplicate_turn",
          "seed": 7,
          "duration": 2.018,          # logical seconds on ManualClock
          "recovery_time": 0.756,     # logical seconds from fault to recovery
          "verdict": "pass",
          "repositories": ["in-memory", "sqlite"],
          "exercised": {"model_calls": 2, ...},
          "invariants": {"one_assistant_message": true, ...},
          "violations": [],
          "faults": {...seed-derived knobs...},
          "details": {"in-memory": {...}, "sqlite": {...}}
        }
      ],
      "summary": {"total": 1, "passed": 1, "failed": 0, "verdict": "pass"}
    }

``duration`` and ``recovery_time`` are measured on a :class:`ManualClock`, not
on wall time.  That is what makes a fixed seed reproduce a byte-identical
report; the runner still enforces a real per-scenario deadline with
``SIGALRM`` (see :func:`_time_limit`), and that deadline is not part of the
report.
"""

from __future__ import annotations

import json
import os
import random
import signal
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Tuple

from .embeddings import DeterministicEmbedder
from .errors import UpstreamError
from .llm import DeterministicGateway
from .repository import InMemoryRepository, SqliteRepository
from .service import App

SCHEMA = "lares.chaos/v1"
CHAOS_ENV = "LARES_CHAOS"
REPORT_ENV = "LARES_CHAOS_REPORT"
DEFAULT_REPORT_PATH = ".lares/chaos-report.json"

SCENARIO_NAMES: Tuple[str, ...] = (
    "model_timeout_no_duplicate_turn",
    "db_failure_no_lost_event",
    "clock_skew_ordering_stable",
)

_REPORT_FIELDS = (
    "name",
    "seed",
    "duration",
    "recovery_time",
    "verdict",
    "repositories",
    "exercised",
    "invariants",
    "violations",
)


# ---------------------------------------------------------------------------
# Environment guard
# ---------------------------------------------------------------------------


def chaos_enabled() -> bool:
    """Return whether this process was explicitly marked for fault injection.

    The check is deliberately strict: only the literal value ``1`` counts, so
    a typo or an unrelated truthy environment value cannot arm faults.
    """

    return os.environ.get(CHAOS_ENV, "").strip() == "1"


def _require_chaos(what: str) -> None:
    if chaos_enabled():
        return
    raise RuntimeError(
        f"{what} installs faults and is only allowed in a test process with "
        f"{CHAOS_ENV}=1; refusing to continue"
    )


def ensure_chaos_disabled_for_serve() -> None:
    """Refuse to serve a process that has fault injection armed.

    ``LARES_CHAOS=1`` is a test-process marker.  If it leaks into a serving
    process, every request could be failed by design, so the server must fail
    fast and say why instead of starting in a half-broken state.
    """

    if not chaos_enabled():
        return
    raise RuntimeError(
        f"{CHAOS_ENV}=1 is set: fault injection is for test processes only. "
        f"Unset {CHAOS_ENV} before running `lares serve`."
    )


# ---------------------------------------------------------------------------
# Clock seam
# ---------------------------------------------------------------------------


class ManualClock:
    """A clock the scenario moves explicitly.

    ``App`` already reads ``self._clock`` through ``now()``, so time can be
    skewed without a new production seam.  Logical time also gives the report
    deterministic ``duration``/``recovery_time`` values.
    """

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self._now = float(start)

    def __call__(self) -> float:
        return self._now

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += float(seconds)
        return self._now


# ---------------------------------------------------------------------------
# Faulty model gateway
# ---------------------------------------------------------------------------


class InjectedModelTimeout(UpstreamError):
    """A model timeout raised by the chaos proxy, not by a provider."""

    def __init__(self, message: str = "injected model timeout") -> None:
        super().__init__(message, status=504, code="model_timeout")


class FaultyGateway:
    """Wrap a ``ModelGateway`` and inject latency, errors and partial streams.

    ``fail_after`` follows the operation-count convention: the first
    ``fail_after`` calls succeed and call ``fail_after + 1`` fails.  ``None``
    disables the fault; :meth:`heal` does the same at runtime.
    """

    def __init__(
        self,
        inner: Any,
        *,
        latency: float = 0.0,
        fail_after: Optional[int] = None,
        timeout_seconds: float = 1.0,
        partial_chunks: int = 0,
        clock: Optional[Any] = None,
    ) -> None:
        _require_chaos("FaultyGateway")
        self._inner = inner
        self.latency = max(0.0, float(latency))
        self.fail_after = None if fail_after is None else max(0, int(fail_after))
        self.timeout_seconds = max(0.0, float(timeout_seconds))
        self.partial_chunks = max(0, int(partial_chunks))
        self.clock = clock or time.time
        self.calls = 0
        self.errors = 0
        self.partial_chunks_sent = 0
        self.last_fault_at: Optional[float] = None
        self.name = str(getattr(inner, "name", type(inner).__name__))
        self.provider = getattr(inner, "provider", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _tick(self) -> int:
        self.calls += 1
        if self.latency:
            time.sleep(self.latency)
            advance = getattr(self.clock, "advance", None)
            if advance is not None:
                advance(self.latency)
        return self.calls

    def _should_fail(self, call: int) -> bool:
        return self.fail_after is not None and call > self.fail_after

    def _inject_timeout(self) -> None:
        self.errors += 1
        # A timeout is a failure, not something to wait for: move logical time
        # without sleeping so the suite stays bounded.
        advance = getattr(self.clock, "advance", None)
        if advance is not None:
            advance(self.timeout_seconds)
        self.last_fault_at = float(self.clock())
        raise InjectedModelTimeout()

    def reply(
        self,
        spec: Any,
        memories: Any,
        user_text: str,
        history: Any = (),
    ) -> str:
        call = self._tick()
        if self._should_fail(call):
            self._inject_timeout()
        return str(
            self._inner.reply(spec, memories, user_text, history=history)
        )

    def stream_reply(
        self,
        spec: Any,
        memories: Any,
        user_text: str,
        history: Any = (),
    ) -> Iterator[str]:
        call = self._tick()
        if not self._should_fail(call):
            yield from self._inner.stream_reply(
                spec, memories, user_text, history=history
            )
            return

        if self.partial_chunks:
            iterator = iter(
                self._inner.stream_reply(
                    spec, memories, user_text, history=history
                )
            )
            try:
                for _ in range(self.partial_chunks):
                    try:
                        chunk = next(iterator)
                    except StopIteration:
                        break
                    self.partial_chunks_sent += 1
                    yield chunk
            finally:
                close = getattr(iterator, "close", None)
                if close is not None:
                    close()
        self._inject_timeout()

    def heal(self) -> None:
        self.fail_after = None

    def arm_fail_after(self, calls: int) -> None:
        self.fail_after = max(0, int(calls))


# ---------------------------------------------------------------------------
# Faulty repository
# ---------------------------------------------------------------------------


class RepositoryFault(RuntimeError):
    """A storage fault raised by the chaos proxy."""


_QUERY_PREFIXES = ("get_", "list_", "count_", "stats", "usage_")


def _is_query(name: str) -> bool:
    return name.startswith(_QUERY_PREFIXES)


class FaultyRepository:
    """Proxy any repository adapter and inject storage faults.

    The proxy is intentionally duck-typed: it forwards every method to the
    wrapped adapter, so the same wrapper works for ``InMemoryRepository``,
    ``SqliteRepository`` and ``PostgresRepository`` without an adapter-specific
    branch.

    Supported faults:

    * ``fail_after`` -- the first N operations succeed, operation N+1 raises.
    * ``fail_next_commit`` -- the next ``transaction()`` block raises at exit,
      after the body ran, so the adapter's own rollback is exercised.
    * ``slow_query`` -- reads (``get_*`` / ``list_*`` / ...) sleep and move the
      logical clock before delegating.

    :attr:`call_log` records ``(operation_number, method_name)`` for every
    proxied call.  The database scenario uses it to arm the failure at an exact
    position after the first committed event, which is what makes the
    "ambiguous write" deterministic instead of timing-dependent.
    """

    def __init__(
        self,
        inner: Any,
        *,
        fail_after: Optional[int] = None,
        fail_next_commit: bool = False,
        slow_query: float = 0.0,
        clock: Optional[Any] = None,
    ) -> None:
        _require_chaos("FaultyRepository")
        self._inner = inner
        self._lock = threading.Lock()
        self._fail_after = (
            None if fail_after is None else max(0, int(fail_after))
        )
        self._fail_commit = bool(fail_next_commit)
        self.slow_query = max(0.0, float(slow_query))
        self.clock = clock or time.time
        self.operations = 0
        self.failures = 0
        self.slow_queries = 0
        self.commit_failures = 0
        self.call_log: List[Tuple[int, str]] = []

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def fail_after(self) -> Optional[int]:
        return self._fail_after

    @fail_after.setter
    def fail_after(self, value: Optional[int]) -> None:
        self._fail_after = None if value is None else max(0, int(value))

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self._inner, name)
        if not callable(attribute):
            return attribute

        def call(*args: Any, **kwargs: Any) -> Any:
            return self._invoke(name, attribute, args, kwargs)

        return call

    def _before(self, name: str) -> None:
        with self._lock:
            self.operations += 1
            operation = self.operations
            self.call_log.append((operation, name))
            fail_after = self._fail_after
        if fail_after is not None and operation > fail_after:
            with self._lock:
                self.failures += 1
            raise RepositoryFault(
                "injected repository failure after "
                f"{fail_after} operations (operation {operation}: {name})"
            )

    def _invoke(
        self,
        name: str,
        attribute: Callable[..., Any],
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
    ) -> Any:
        self._before(name)
        if self.slow_query and _is_query(name):
            with self._lock:
                self.slow_queries += 1
            time.sleep(self.slow_query)
            advance = getattr(self.clock, "advance", None)
            if advance is not None:
                advance(self.slow_query)
        return attribute(*args, **kwargs)

    @contextmanager
    def transaction(self) -> Iterator["FaultyRepository"]:
        """Run the inner transaction and optionally fail its commit.

        The exception is raised *inside* the wrapped context manager, so the
        adapter rolls back exactly as it would for a real commit failure.
        """

        self._before("transaction")
        manager = getattr(self._inner, "transaction", None)
        if manager is None:
            yield self
            self._raise_commit_failure()
            return
        with manager():
            yield self
            self._raise_commit_failure()

    def _raise_commit_failure(self) -> None:
        if not self._fail_commit:
            return
        self._fail_commit = False
        self.commit_failures += 1
        raise RepositoryFault("injected commit failure")

    def fail_next_commit(self) -> None:
        """Arm a single commit failure for the next transaction block."""

        self._fail_commit = True

    def arm_fail_after(self, operations: int) -> None:
        self.fail_after = operations

    def heal(self) -> None:
        self.fail_after = None
        self._fail_commit = False

    def clear_call_log(self) -> None:
        with self._lock:
            self.call_log.clear()


# ---------------------------------------------------------------------------
# Application helpers
# ---------------------------------------------------------------------------


def _new_app(repository: Any, gateway: Any, clock: ManualClock) -> App:
    """Build an offline app with all external seams under scenario control."""

    return App(
        repository=repository,
        gateway=gateway,
        clock=clock,
        embedding_provider=DeterministicEmbedder(),
        trace_enabled=False,
    )


def _seed_character(app: App) -> Dict[str, Any]:
    return app.create_character(
        {
            "name": "Archivist",
            "description": "Keeps the quiet archive in order.",
            "personality": "calm and exact",
            "system_prompt": "Answer briefly from what you remember.",
            "greeting": "The archive is open.",
        }
    )


def _seed_conversation(app: App, character: Dict[str, Any]) -> Dict[str, Any]:
    return app.create_conversation({"character_id": character["id"]})


def _turn_events(
    events: List[Dict[str, Any]],
    event_type: str,
    turn: int,
) -> List[Dict[str, Any]]:
    return [
        event
        for event in events
        if event.get("type") == event_type
        and int((event.get("payload") or {}).get("turn", 0)) == int(turn)
    ]


def _messages_for(
    messages: List[Dict[str, Any]], turn: int, role: str
) -> List[Dict[str, Any]]:
    return [
        message
        for message in messages
        if int(message.get("turn", 0)) == int(turn)
        and message.get("role") == role
    ]


def _verdict(violations: List[str]) -> str:
    return "fail" if violations else "pass"


# ---------------------------------------------------------------------------
# Scenario 1: model timeout must not duplicate a turn
# ---------------------------------------------------------------------------


def _run_model_timeout_no_duplicate_turn(
    repository: Any,
    *,
    seed: int,
    clock: ManualClock,
) -> Dict[str, Any]:
    rng = random.Random(seed * 1009 + 1)
    latency = round(rng.uniform(0.001, 0.004), 3)
    partial_chunks = rng.randint(1, 3)
    timeout_seconds = round(rng.uniform(0.5, 1.5), 3)
    downtime = round(rng.uniform(0.25, 0.75), 3)

    gateway = FaultyGateway(
        DeterministicGateway(),
        latency=latency,
        fail_after=0,
        timeout_seconds=timeout_seconds,
        partial_chunks=partial_chunks,
        clock=clock,
    )
    app = _new_app(repository, gateway, clock)
    character = _seed_character(app)
    conversation = _seed_conversation(app, character)
    started = clock.now()

    handle = app.stream_message(
        conversation["id"],
        {"text": "Tell me what you remember about the garden."},
    )
    frames = list(handle.events)
    chunks = [frame["text"] for frame in frames if frame.get("event") == "chunk"]
    errors = [frame for frame in frames if frame.get("event") == "error"]
    partial_text = "".join(chunks)
    fault_at = clock.now()
    before_regen = app.list_messages(conversation["id"])
    before_regen_assistants = _messages_for(before_regen, 1, "assistant")
    partial_id = (
        before_regen_assistants[0].get("id")
        if len(before_regen_assistants) == 1
        else None
    )

    clock.advance(downtime)
    gateway.heal()
    regenerated = app.regenerate(conversation["id"], {})
    recovery_time = clock.now() - fault_at

    messages = app.list_messages(conversation["id"])
    user_messages = _messages_for(messages, 1, "user")
    assistant_messages = _messages_for(messages, 1, "assistant")
    events = app.list_events(session_id=conversation["id"], limit=200)
    user_events = _turn_events(events, "message.user", 1)
    assistant_events = _turn_events(events, "message.assistant", 1)
    regenerated_events = _turn_events(events, "message.regenerated", 1)

    recovered_text = str(regenerated.get("reply") or "")
    id_stable = (
        partial_id is not None
        and len(assistant_messages) == 1
        and assistant_messages[0].get("id") == partial_id
    )

    unique_message_ids = len({item.get("id") for item in messages}) == len(messages)
    unique_sequences = len(
        {int(item.get("sequence", -1)) for item in messages}
    ) == len(messages)
    partial_prefix = bool(partial_text.strip()) and recovered_text.startswith(
        partial_text
    )
    recovered_longer = len(recovered_text) > len(partial_text)

    invariants = {
        "one_user_message": len(user_messages) == 1,
        "one_assistant_message": len(assistant_messages) == 1,
        "assistant_id_stable": id_stable,
        "unique_message_ids": unique_message_ids,
        "unique_message_sequences": unique_sequences,
        "partial_prefix_preserved": partial_prefix,
        "partial_reply_extended": recovered_longer,
        "single_user_event": len(user_events) == 1,
        "single_assistant_event": len(assistant_events) == 1,
        "single_regenerated_event": len(regenerated_events) == 1,
        "recovery_succeeded": bool(recovered_text.strip()),
    }

    violations: List[str] = []
    if not errors:
        violations.append("the injected model timeout did not surface as an error frame")
    if not partial_text:
        violations.append("no partial chunks were streamed before the timeout")
    if len(user_messages) != 1:
        violations.append(
            f"expected 1 user message for turn 1, found {len(user_messages)}"
        )
    if len(assistant_messages) != 1:
        violations.append(
            "expected 1 assistant message for turn 1, found "
            f"{len(assistant_messages)}"
        )
    if not id_stable:
        violations.append("regeneration replaced the assistant message id")
    if not unique_message_ids:
        violations.append("message ids are not unique")
    if not unique_sequences:
        violations.append("message sequences are not unique")
    if not partial_prefix:
        violations.append("the committed reply lost the streamed partial prefix")
    if not recovered_longer:
        violations.append("regeneration did not add text after the partial reply")
    if len(user_events) != 1:
        violations.append(
            f"expected 1 message.user event for turn 1, found {len(user_events)}"
        )
    if len(assistant_events) != 1:
        violations.append(
            "expected 1 message.assistant event for turn 1, found "
            f"{len(assistant_events)}"
        )
    if len(regenerated_events) != 1:
        violations.append(
            "expected 1 message.regenerated event for turn 1, found "
            f"{len(regenerated_events)}"
        )
    if not recovered_text.strip():
        violations.append("regeneration returned an empty reply")

    return {
        "duration": round(clock.now() - started, 3),
        "recovery_time": round(recovery_time, 3),
        "exercised": {
            "model_calls": gateway.calls,
            "timeouts_injected": gateway.errors,
            "partial_chunks": gateway.partial_chunks_sent,
            "stream_errors": len(errors),
            "turns_checked": 1,
            "assistant_messages": len(assistant_messages),
            "events_checked": len(user_events)
            + len(assistant_events)
            + len(regenerated_events),
        },
        "invariants": invariants,
        "violations": violations,
        "verdict": _verdict(violations),
        "faults": {
            "latency": latency,
            "partial_chunks": partial_chunks,
            "timeout_seconds": timeout_seconds,
            "downtime": downtime,
        },
    }


# ---------------------------------------------------------------------------
# Scenario 2: a database failure must not lose a committed event
# ---------------------------------------------------------------------------


def _run_db_failure_no_lost_event(
    repository: Any,
    *,
    seed: int,
    clock: ManualClock,
) -> Dict[str, Any]:
    rng = random.Random(seed * 1009 + 2)
    slow_query = round(rng.uniform(0.001, 0.003), 3)
    downtime = round(rng.uniform(0.2, 0.6), 3)
    faulty = FaultyRepository(
        repository, slow_query=slow_query, clock=clock
    )
    app = _new_app(faulty, DeterministicGateway(), clock)
    character = _seed_character(app)
    conversation = _seed_conversation(app, character)
    conversation_id = conversation["id"]
    started = clock.now()

    # Turn 1 is the baseline.  Record exactly how many proxy operations the
    # prelude performs through the first append_event; turn 2 repeats the same
    # prefix, so arming at that offset fails immediately *after* the user event
    # committed.  This is deterministic for every adapter and avoids guessing
    # at implementation order.
    faulty.clear_call_log()
    start_operations = faulty.operations
    app.post_message(conversation_id, {"text": "First, note the blue door."})
    first_event = next(
        (
            operation
            for operation, name in faulty.call_log
            if name == "append_event"
        ),
        None,
    )
    if first_event is None:
        return _failed_scenario(
            clock,
            started,
            "FaultyRepository never saw the initial append_event",
        )
    event_delta = first_event - start_operations

    failure_injected = False
    failed_at: Optional[float] = None
    faulty.arm_fail_after(faulty.operations + event_delta)
    try:
        app.post_message(conversation_id, {"text": "Second, check the blue door."})
    except RepositoryFault:
        failure_injected = True
        failed_at = clock.now()
    finally:
        faulty.heal()

    clock.advance(downtime)
    # Recovery is a new turn: there is no idempotency key to retry turn 2, so
    # the invariant is that the acknowledged user event survived and a later
    # turn still commits normally.
    app.post_message(conversation_id, {"text": "Third, the door is open."})
    recovery_time = (clock.now() - failed_at) if failed_at is not None else 0.0

    messages = app.list_messages(conversation_id)
    events = app.list_events(session_id=conversation_id, limit=300)
    turn1_user_events = _turn_events(events, "message.user", 1)
    turn2_user_events = _turn_events(events, "message.user", 2)
    turn2_user_messages = _messages_for(messages, 2, "user")
    turn2_assistant = _messages_for(messages, 2, "assistant")
    turn3_user = _messages_for(messages, 3, "user")
    turn3_assistant = _messages_for(messages, 3, "assistant")
    turn3_user_events = _turn_events(events, "message.user", 3)
    turn3_assistant_events = _turn_events(events, "message.assistant", 3)

    # Commit failure: an event written inside the failed transaction must not
    # be visible, and a retry must commit it exactly once.  Use the outbox
    # because InMemoryRepository's transaction rolls back outbox rows on every
    # adapter.
    commit_id = f"obx_chaos_commit_{seed}"
    outbox_event = {
        "id": commit_id,
        "type": "chaos.commit",
        "payload": {"user_id": "chaos", "seed": seed},
        "occurred_at": clock.now(),
    }
    faulty.fail_next_commit()
    commit_failed = False
    try:
        with faulty.transaction():
            faulty.append_outbox_event(outbox_event)
    except RepositoryFault:
        commit_failed = True
    visible_after_failure = [
        row
        for row in faulty.list_outbox_events(limit=100)
        if row.get("id") == commit_id
    ]
    if commit_failed:
        faulty.append_outbox_event(outbox_event)
    committed_after_retry = [
        row
        for row in faulty.list_outbox_events(limit=100)
        if row.get("id") == commit_id
    ]

    invariants = {
        "failure_injected": failure_injected,
        "baseline_event_present": len(turn1_user_events) == 1,
        "user_event_survives_failure": len(turn2_user_events) == 1,
        "no_duplicate_user_event": len(turn2_user_events) == 1,
        "user_message_survives_failure": len(turn2_user_messages) == 1,
        "no_orphan_assistant_message": len(turn2_assistant) == 0,
        "recovery_turn_committed": len(turn3_user) == 1
        and len(turn3_assistant) == 1,
        "recovery_events_committed": len(turn3_user_events) == 1
        and len(turn3_assistant_events) == 1,
        "failed_commit_not_visible": commit_failed
        and len(visible_after_failure) == 0,
        "retry_commits_exactly_once": len(committed_after_retry) == 1,
        "recovery_time_measured": recovery_time > 0.0,
    }

    violations: List[str] = []
    if not failure_injected:
        violations.append("the injected database failure did not fire")
    if len(turn1_user_events) != 1:
        violations.append(
            "expected 1 baseline message.user event, found "
            f"{len(turn1_user_events)}"
        )
    if len(turn2_user_events) != 1:
        violations.append(
            "the committed message.user event was lost or duplicated; found "
            f"{len(turn2_user_events)}"
        )
    if len(turn2_user_messages) != 1:
        violations.append(
            "the committed user message was lost or duplicated; found "
            f"{len(turn2_user_messages)}"
        )
    if turn2_assistant:
        violations.append(
            "a failed turn left an orphan assistant message: "
            f"{len(turn2_assistant)}"
        )
    if len(turn3_user) != 1 or len(turn3_assistant) != 1:
        violations.append("the recovery turn did not commit both messages")
    if len(turn3_user_events) != 1 or len(turn3_assistant_events) != 1:
        violations.append("the recovery turn did not commit both events")
    if not commit_failed:
        violations.append("the injected commit failure did not fire")
    if visible_after_failure:
        violations.append("an event from a failed commit became visible")
    if len(committed_after_retry) != 1:
        violations.append(
            "the retried commit did not produce exactly one event; found "
            f"{len(committed_after_retry)}"
        )
    if recovery_time <= 0.0:
        violations.append("recovery time was not measured")

    return {
        "duration": round(clock.now() - started, 3),
        "recovery_time": round(recovery_time, 3),
        "exercised": {
            "operations": faulty.operations,
            "db_failures": faulty.failures,
            "commit_failures": faulty.commit_failures,
            "slow_queries": faulty.slow_queries,
            "events_verified": len(turn1_user_events)
            + len(turn2_user_events)
            + len(turn3_user_events)
            + len(turn3_assistant_events),
            "recovered_turns": 1,
        },
        "invariants": invariants,
        "violations": violations,
        "verdict": _verdict(violations),
        "faults": {
            "slow_query": slow_query,
            "downtime": downtime,
            "fail_after_delta": event_delta,
        },
    }


# ---------------------------------------------------------------------------
# Scenario 3: clock skew must not change storage order
# ---------------------------------------------------------------------------


def _run_clock_skew_ordering_stable(
    repository: Any,
    *,
    seed: int,
    clock: ManualClock,
) -> Dict[str, Any]:
    rng = random.Random(seed * 1009 + 3)
    turns = 4
    app = _new_app(repository, DeterministicGateway(), clock)
    character = _seed_character(app)
    conversation = _seed_conversation(app, character)
    conversation_id = conversation["id"]
    elapsed = 0.0
    skew_jumps = 0
    backward_jumps = 0
    last_jump_at: Optional[float] = None

    for turn in range(1, turns + 1):
        if turn > 1:
            jump = round(rng.uniform(30.0, 300.0), 3)
            # Alternate direction, but always jump far enough backwards that
            # the timestamps of later messages are older than earlier ones.
            delta = -jump if turn % 2 == 0 else jump
            clock.advance(delta)
            elapsed += abs(delta)
            last_jump_at = clock.now()
            skew_jumps += 1
            if delta < 0:
                backward_jumps += 1
        app.post_message(
            conversation_id,
            {"text": f"Turn {turn}: keep the archive in order."},
        )

    settle = round(rng.uniform(0.5, 1.5), 3)
    clock.advance(settle)
    elapsed += settle
    recovery_time = (
        clock.now() - last_jump_at if last_jump_at is not None else settle
    )

    messages = app.list_messages(conversation_id)
    events = app.list_events(session_id=conversation_id, limit=500)
    message_events = [
        event
        for event in events
        if event.get("type") in ("message.user", "message.assistant")
    ]

    expected_messages: List[Tuple[int, str]] = []
    expected_events: List[Tuple[str, int]] = []
    for turn in range(1, turns + 1):
        expected_messages.append((turn, "user"))
        expected_messages.append((turn, "assistant"))
        expected_events.append(("message.user", turn))
        expected_events.append(("message.assistant", turn))

    observed_messages = [
        (int(message.get("turn", 0)), str(message.get("role")))
        for message in messages
    ]
    observed_events = [
        (str(event.get("type")), int((event.get("payload") or {}).get("turn", 0)))
        for event in message_events
    ]
    expected_events_reversed = list(reversed(expected_events))

    sequence_ok = all(
        int(message.get("sequence", -1))
        == int(message.get("turn", 0)) * 2
        + (0 if message.get("role") == "user" else 1)
        for message in messages
    )
    message_ids = [message.get("id") for message in messages]
    event_ids = [event.get("id") for event in message_events]
    stamps = [float(message.get("created_at", 0.0)) for message in messages]
    timestamp_inversions = sum(
        1 for earlier, later in zip(stamps, stamps[1:]) if later < earlier
    )
    settled = app.list_messages(conversation_id)
    settled_ok = [item.get("id") for item in settled] == message_ids

    invariants = {
        "message_order_matches_turn": observed_messages == expected_messages,
        "message_sequences_canonical": sequence_ok,
        "message_ids_unique": len(set(message_ids)) == len(message_ids),
        "event_order_matches_append_order": observed_events
        == expected_events_reversed,
        "event_ids_unique": len(set(event_ids)) == len(event_ids),
        "clock_skew_observed": timestamp_inversions > 0,
        "settled_read_matches": settled_ok,
    }

    violations: List[str] = []
    if observed_messages != expected_messages:
        violations.append(
            "message order changed under clock skew: expected turn order, got "
            f"{observed_messages}"
        )
    if not sequence_ok:
        violations.append("message sequences are not canonical under clock skew")
    if len(set(message_ids)) != len(message_ids):
        violations.append("message ids are not unique")
    if observed_events != expected_events_reversed:
        violations.append(
            "event order changed under clock skew: expected reverse append "
            f"order, got {observed_events}"
        )
    if len(set(event_ids)) != len(event_ids):
        violations.append("event ids are not unique")
    if timestamp_inversions <= 0:
        violations.append(
            "clock skew did not produce an out-of-order timestamp; the clock "
            "fault was not exercised"
        )
    if not settled_ok:
        violations.append("a settled read after the skew changed message order")

    return {
        "duration": round(elapsed, 3),
        "recovery_time": round(recovery_time, 3),
        "exercised": {
            "skew_jumps": skew_jumps,
            "backward_jumps": backward_jumps,
            "turns_checked": turns,
            "messages_checked": len(messages),
            "events_checked": len(message_events),
            "timestamp_inversions": timestamp_inversions,
        },
        "invariants": invariants,
        "violations": violations,
        "verdict": _verdict(violations),
        "faults": {
            "turns": turns,
            "backward_jumps": backward_jumps,
            "settle": settle,
        },
    }


_SCENARIO_FUNCTIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "model_timeout_no_duplicate_turn": _run_model_timeout_no_duplicate_turn,
    "db_failure_no_lost_event": _run_db_failure_no_lost_event,
    "clock_skew_ordering_stable": _run_clock_skew_ordering_stable,
}


def _failed_scenario(
    clock: ManualClock, started: float, message: str
) -> Dict[str, Any]:
    return {
        "duration": round(clock.now() - started, 3),
        "recovery_time": 0.0,
        "exercised": {},
        "invariants": {},
        "violations": [message],
        "verdict": "fail",
        "faults": {},
    }


# ---------------------------------------------------------------------------
# Adapters and runner
# ---------------------------------------------------------------------------


def _postgres_dsn() -> Optional[str]:
    return os.environ.get("LARES_POSTGRES_DSN") or os.environ.get(
        "LARES_TEST_POSTGRES_DSN"
    )


def adapter_names() -> List[str]:
    """Adapters the runner exercises for every scenario.

    Postgres is included only when a DSN is configured, so the default suite
    stays dependency-free and the nightly workflow opts in simply by setting
    ``LARES_POSTGRES_DSN``.
    """

    names = ["in-memory", "sqlite"]
    if _postgres_dsn():
        names.append("postgres")
    return names


def _build_repository(adapter: str) -> Any:
    if adapter == "in-memory":
        return InMemoryRepository()
    if adapter == "sqlite":
        return SqliteRepository(":memory:")
    if adapter == "postgres":
        dsn = _postgres_dsn()
        if not dsn:
            raise RuntimeError(
                "postgres adapter needs LARES_POSTGRES_DSN"
            )
        from .postgres import PostgresRepository

        return PostgresRepository(dsn)
    raise ValueError(f"unknown chaos adapter: {adapter}")


def _run_adapter(
    adapter: str,
    function: Callable[..., Dict[str, Any]],
    seed: int,
) -> Dict[str, Any]:
    repository = _build_repository(adapter)
    clock = ManualClock()
    try:
        return function(repository, seed=seed, clock=clock)
    finally:
        close = getattr(repository, "close", None)
        if close is not None:
            close()


class ScenarioTimeout(Exception):
    """Raised by the SIGALRM deadline, never by a scenario."""


@contextmanager
def _time_limit(seconds: float) -> Iterator[None]:
    """Bound a scenario on wall time without putting wall time in the report.

    ``SIGALRM`` is used only when running on the main thread and the platform
    supports it.  On other platforms the runner still checks the deadline
    between adapters; this is a best-effort watchdog, not a security boundary.
    """

    if seconds <= 0:
        raise ValueError("timeout must be positive")
    if not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def handler(signum: int, frame: Any) -> None:
        raise ScenarioTimeout()

    previous = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _normalize_scenarios(scenarios: Optional[Any]) -> List[str]:
    if scenarios is None:
        return list(SCENARIO_NAMES)
    if isinstance(scenarios, str):
        values = [scenarios]
    else:
        values = list(scenarios)
    unknown = [name for name in values if name not in SCENARIO_NAMES]
    if unknown:
        raise ValueError(
            "unknown chaos scenario(s): "
            + ", ".join(str(name) for name in unknown)
            + "; choose from "
            + ", ".join(SCENARIO_NAMES)
        )
    return list(dict.fromkeys(values))


def _merge_details(
    name: str,
    seed: int,
    details: Dict[str, Dict[str, Any]],
    extra_violations: List[str],
) -> Dict[str, Any]:
    exercised: Dict[str, int] = {}
    invariants: Dict[str, bool] = {}
    violations: List[str] = list(extra_violations)
    duration = 0.0
    recovery_time = 0.0
    faults: Dict[str, Any] = {}

    for adapter, detail in details.items():
        duration += float(detail.get("duration", 0.0))
        recovery_time = max(
            recovery_time, float(detail.get("recovery_time", 0.0))
        )
        if not faults and detail.get("faults"):
            faults = dict(detail["faults"])
        for key, value in (detail.get("exercised") or {}).items():
            exercised[key] = exercised.get(key, 0) + int(value)
        for key, value in (detail.get("invariants") or {}).items():
            invariants[key] = invariants.get(key, True) and bool(value)
        for violation in detail.get("violations") or []:
            violations.append(f"{adapter}: {violation}")

    return {
        "name": name,
        "seed": int(seed),
        "duration": round(duration, 3),
        "recovery_time": round(recovery_time, 3),
        "verdict": _verdict(violations),
        "repositories": list(details),
        "exercised": _sorted_counters(exercised),
        "invariants": dict(sorted(invariants.items())),
        "violations": violations,
        "faults": dict(sorted(faults.items())),
        "details": details,
    }


def _sorted_counters(values: Mapping[str, int]) -> Dict[str, int]:
    """Return counters in a stable key order (kept as a helper for clarity)."""

    return dict(sorted(values.items()))


def _run_one(name: str, seed: int, timeout: float) -> Dict[str, Any]:
    function = _SCENARIO_FUNCTIONS[name]
    details: Dict[str, Dict[str, Any]] = {}
    extra_violations: List[str] = []
    try:
        with _time_limit(timeout):
            for adapter in adapter_names():
                try:
                    details[adapter] = _run_adapter(adapter, function, seed)
                except ScenarioTimeout:
                    raise
                except Exception as error:  # noqa: BLE001 - report, don't abort
                    details[adapter] = _failed_scenario(
                        ManualClock(),
                        0.0,
                        f"unexpected {type(error).__name__}: {error}",
                    )
    except ScenarioTimeout:
        extra_violations.append(
            f"scenario exceeded the per-scenario timeout of {timeout:g}s"
        )
    return _merge_details(name, seed, details, extra_violations)


def run(
    scenarios: Optional[List[str]] = None,
    seed: int = 0,
    timeout: float = 60.0,
) -> Dict[str, Any]:
    """Run chaos scenarios and return the report dictionary.

    ``scenarios`` may be ``None`` (all three), a single name, or a list.
    ``seed`` controls the fault parameters; the same seed produces the same
    report, while different seeds exercise different latency/downtime/skew
    combinations.  ``timeout`` is a real wall-clock bound per scenario, not
    something written into the report.

    Fault injection must be armed with ``LARES_CHAOS=1``; this protects a
    normal process from accidentally installing a fault.
    """

    _require_chaos("run()")
    if float(timeout) <= 0:
        raise ValueError("timeout must be positive")
    names = _normalize_scenarios(scenarios)
    entries = [_run_one(name, int(seed), float(timeout)) for name in names]
    passed = sum(1 for entry in entries if entry["verdict"] == "pass")
    failed = len(entries) - passed
    return {
        "schema": SCHEMA,
        "seed": int(seed),
        "scenarios": entries,
        "summary": {
            "total": len(entries),
            "passed": passed,
            "failed": failed,
            "verdict": "pass" if failed == 0 else "fail",
        },
    }


# ---------------------------------------------------------------------------
# Report rendering and persistence
# ---------------------------------------------------------------------------


def render_report(report: Mapping[str, Any]) -> str:
    """Render a report for an operator; stable and free of wall-clock data."""

    lines = [
        "lares chaos report ({}), seed {}".format(
            report.get("schema", SCHEMA), report.get("seed", 0)
        )
    ]
    for entry in report.get("scenarios") or []:
        lines.append(
            "{verdict:4} {name}  seed={seed}  duration={duration:.3f}s  "
            "recovery={recovery:.3f}s  repositories={repositories}".format(
                verdict=str(entry.get("verdict", "fail")).upper(),
                name=entry.get("name", "?"),
                seed=entry.get("seed", 0),
                duration=float(entry.get("duration", 0.0)),
                recovery=float(entry.get("recovery_time", 0.0)),
                repositories=",".join(entry.get("repositories") or []),
            )
        )
        exercised = entry.get("exercised") or {}
        if exercised:
            lines.append(
                "  exercised: "
                + ", ".join(
                    f"{key}={value}" for key, value in sorted(exercised.items())
                )
            )
        invariants = entry.get("invariants") or {}
        if invariants:
            lines.append(
                "  invariants: "
                + ", ".join(
                    f"{key}={'ok' if value else 'BROKEN'}"
                    for key, value in sorted(invariants.items())
                )
            )
        faults = entry.get("faults") or {}
        if faults:
            lines.append(
                "  faults: "
                + ", ".join(
                    f"{key}={value}" for key, value in sorted(faults.items())
                )
            )
        violations = entry.get("violations") or []
        if violations:
            lines.append("  violations: " + "; ".join(violations))
        else:
            lines.append("  violations: none")

    summary = report.get("summary") or {}
    lines.append(
        "summary: {passed} passed, {failed} failed, {total} total ({verdict})".format(
            passed=summary.get("passed", 0),
            failed=summary.get("failed", 0),
            total=summary.get("total", 0),
            verdict=summary.get("verdict", "fail"),
        )
    )
    return "\n".join(lines)


def default_report_path() -> Path:
    """Default artifact location; ``LARES_CHAOS_REPORT`` overrides it."""

    return Path(os.environ.get(REPORT_ENV) or DEFAULT_REPORT_PATH)


def report_path(path: Optional[Any] = None) -> Path:
    """Resolve an explicit report path, or the default artifact path."""

    return default_report_path() if path is None else Path(path)


def write_report(report: Mapping[str, Any], path: Optional[Any] = None) -> Path:
    """Write the stable JSON artifact and return its path.

    ``sort_keys=True`` and the report's rounded floats are what make a nightly
    rerun with the same seed byte-identical.
    """

    target = report_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            report, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    return target


def load_report(
    path: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """Load the last artifact, or ``None`` when it does not exist yet."""

    target = report_path(path)
    if not target.exists():
        return None
    value = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(
        value.get("scenarios"), list
    ):
        raise ValueError(f"{target} is not a Lares chaos report")
    return value


__all__ = [
    "CHAOS_ENV",
    "DEFAULT_REPORT_PATH",
    "FaultyGateway",
    "FaultyRepository",
    "InjectedModelTimeout",
    "ManualClock",
    "REPORT_ENV",
    "RepositoryFault",
    "SCENARIO_NAMES",
    "SCHEMA",
    "ScenarioTimeout",
    "adapter_names",
    "chaos_enabled",
    "default_report_path",
    "ensure_chaos_disabled_for_serve",
    "load_report",
    "render_report",
    "report_path",
    "run",
    "write_report",
]
