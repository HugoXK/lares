"""Deterministic fault injection for the model and repository paths (#65 / P61).

A green chaos run must prove the fault landed: a scenario that never failed a
call is a violation, not a pass. ``FaultyGateway`` and ``FaultyRepository``
refuse to build unless ``LARES_CHAOS=1`` is set, so a fault cannot reach a
deployment by accident. One seed reproduces one report: the fingerprint covers
parameters and counters, never the wall clock.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

CHAOS_ENV = "LARES_CHAOS"
SCENARIO_TIMEOUT_SECONDS = 30.0
Environ = Mapping[str, str]
INVARIANTS = (
    "one_user_row_per_turn",
    "no_assistant_row_for_a_timed_out_turn",
    "one_assistant_row_per_completed_turn",
    "no_partial_reply_persisted",
)


class ChaosGuardError(RuntimeError):
    """A fault was requested without ``LARES_CHAOS=1``."""


class ChaosViolation(RuntimeError):
    """A caller error: the caller must see it, not a scenario verdict."""


def require_chaos(environ: Optional[Environ] = None) -> None:
    source = os.environ if environ is None else environ
    if str(source.get(CHAOS_ENV, "")).strip() != "1":
        raise ChaosGuardError(
            "fault injection requires LARES_CHAOS=1: this looks like a "
            "deployment, where a chaos fault would be an incident"
        )


@dataclass(frozen=True)
class ModelFault:
    """Fail the first ``fail_calls`` model calls, each after a delay."""

    fail_calls: int = 1
    latency_seconds: float = 0.02
    partial_chunks: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FaultyGateway:
    """A gateway that injects a seeded model fault and counts what it did."""

    name = "chaos"
    provider = "chaos"

    def __init__(
        self, inner: Any, fault: ModelFault, *, environ: Optional[Environ] = None
    ) -> None:
        require_chaos(environ)
        self.inner = inner
        self.fault = fault
        self.calls = 0
        self.errors = 0
        self.partial_streams = 0
        self.delays = 0
        # Every successful full reply the inner gateway produced. The scenario
        # compares the persisted row to this, not to the app's own response:
        # an app that persists and reports the same prefix must still go red.
        self.replies: List[str] = []

    @property
    def exercised(self) -> Dict[str, Any]:
        """The counters a passing verdict has to stand on (counts, not seconds)."""

        return {
            "model_calls": self.calls,
            "model_errors": self.errors,
            "model_partial_streams": self.partial_streams,
            "model_delays": self.delays,
        }

    def _fault(self) -> None:
        if self.fault.latency_seconds > 0:
            self.delays += 1
            time.sleep(self.fault.latency_seconds)
        if self.calls <= self.fault.fail_calls:
            self.errors += 1
            raise TimeoutError(
                f"injected model timeout on call {self.calls} "
                f"of {self.fault.fail_calls}"
            )

    def reply(self, *args: Any, **kwargs: Any) -> str:
        self.calls += 1
        self._fault()
        text = self.inner.reply(*args, **kwargs)
        self.replies.append(str(text))
        return text

    def stream_reply(self, *args: Any, **kwargs: Any) -> Iterator[str]:
        self.calls += 1
        self._fault()
        stream = self.inner.stream_reply(*args, **kwargs)
        if not self.fault.partial_chunks:
            yield from stream
            return
        # A stream that dies after its first deltas is the interesting shape: the
        # caller already saw text it cannot take back.
        yield from itertools.islice(stream, self.fault.partial_chunks)
        self.partial_streams += 1
        raise TimeoutError("injected partial stream")


def fault_for_seed(seed: int) -> ModelFault:
    """Derive the fault parameters from the seed, deterministically."""

    rng = random.Random(seed)
    return ModelFault(fail_calls=rng.randint(1, 2), latency_seconds=rng.uniform(0.005, 0.04))


@dataclass(frozen=True)
class RepositoryFault:
    """Fail one repository method after a deterministic number of calls.

    ``after_calls`` lets a scenario leave the first calls healthy, so a failure
    can land *after* a turn was persisted. Raising before the wrapped method
    runs is deliberate: a failed call must look like the database refused it,
    not like a partially applied write.
    """

    method: str = "claim_outbox_events"
    fail_calls: int = 1
    after_calls: int = 0
    latency_seconds: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FaultyRepository:
    """A repository proxy that injects a seeded failure and counts the damage."""

    def __init__(
        self,
        inner: Any,
        fault: RepositoryFault,
        *,
        environ: Optional[Environ] = None,
    ) -> None:
        require_chaos(environ)
        self.inner = inner
        self.fault = fault
        self.calls = 0
        self.errors = 0
        self.delays = 0

    @property
    def exercised(self) -> Dict[str, Any]:
        return {
            "db_calls": self.calls,
            "db_errors": self.errors,
            "db_delays": self.delays,
        }

    def __getattr__(self, name: str) -> Any:
        attribute = getattr(self.inner, name)
        if name != self.fault.method or not callable(attribute):
            return attribute

        def injected(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.fault.latency_seconds > 0:
                self.delays += 1
                time.sleep(self.fault.latency_seconds)
            first = self.fault.after_calls + 1
            last = first + max(0, self.fault.fail_calls) - 1
            if first <= self.calls <= last:
                self.errors += 1
                raise OSError(
                    f"injected database failure in {name} on call {self.calls}"
                )
            return attribute(*args, **kwargs)

        return injected


def repository_fault_for_seed(seed: int) -> RepositoryFault:
    """Alternate between the claim and the commit, so both halves are drilled."""

    rng = random.Random(seed)
    method = (
        "claim_outbox_events"
        if rng.randint(0, 1) == 0
        else "complete_outbox_event"
    )
    return RepositoryFault(method=method, fail_calls=1)


@dataclass
class ScenarioReport:
    """What one scenario saw; the fingerprint is the reproducible part."""

    scenario: str
    seed: int
    ok: bool
    invariants: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    exercised: Dict[str, Any] = field(default_factory=dict)
    parameters: Dict[str, Any] = field(default_factory=dict)
    recovery_seconds: float = 0.0
    duration_seconds: float = 0.0

    @property
    def fingerprint(self) -> str:
        """Same seed, same bytes: the durations stay out of this hash."""

        canonical = asdict(self)
        del canonical["recovery_seconds"], canonical["duration_seconds"]
        payload = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def as_dict(self) -> Dict[str, Any]:
        document = asdict(self)
        document["fingerprint"] = self.fingerprint
        # Rounded for reading only: they never enter the fingerprint.
        document["recovery_seconds"] = round(self.recovery_seconds, 4)
        document["duration_seconds"] = round(self.duration_seconds, 4)
        return document


@contextmanager
def _sandbox_app(gateway: Any) -> Iterator[Any]:
    """A throwaway SQLite app under a temporary directory the run owns.

    The repository is closed before the directory disappears, and the directory
    is removed even when the scenario raises: a drill leaves no ``lares-chaos-*``
    tree behind.
    """

    from .repository import SqliteRepository
    from .service import App

    with tempfile.TemporaryDirectory(prefix="lares-chaos-") as root:
        app = App(
            repository=SqliteRepository(os.path.join(root, "lares.db")),
            gateway=gateway,
            trace_enabled=False,
        )
        try:
            card = {
                "name": "Aurelia",
                "description": "A quiet archivist.",
                "system_prompt": "You are Aurelia.",
                "canon": ["Aurelia keeps the ledger."],
            }
            character = app.create_character(card)
            yield app, app.create_conversation({"character_id": character["id"]})
        finally:
            app.repo.close()


def _move_assistant_rows(app: Any, conversation_id: str, turn: int) -> None:
    """Test mutant: put every assistant row on ``turn``, the reported ghost."""

    rows = [dict(row) for row in _rows(app, conversation_id)]
    for row in rows:
        if row.get("role") == "assistant":
            row["turn"] = int(turn)
    app.repo.replace_messages(conversation_id, rows)


def _rows(app: Any, conversation_id: str) -> List[Dict[str, Any]]:
    return list(app.repo.list_messages(conversation_id))


def _break_before_the_model_call(app: Any) -> None:
    """Persist the assistant row before the model answers: the regression.

    A timeout then leaves a ghost reply and the retry adds a second one for that
    turn. This is the twin the scenario has to go red on.
    """

    original = app._post_message_body

    def broken(context: Dict[str, Any], now: float) -> Dict[str, Any]:
        app._append_message(
            context["conversation"]["id"],
            "assistant",
            "",
            context["turn"],
            engine="chaos-broken",
        )
        return original(context, now)

    app._post_message_body = broken  # type: ignore[method-assign]


def model_timeout_no_duplicate_turn(
    seed: int = 0,
    *,
    broken: bool = False,
    wrong_assistant_turn: bool = False,
    duplicate_user_turn: bool = False,
    truncate_assistant_reply: bool = False,
    environ: Optional[Environ] = None,
) -> ScenarioReport:
    """A model timeout must leave no assistant reply and no duplicate turn."""

    from .llm import DeterministicGateway

    started = time.monotonic()
    fault = fault_for_seed(seed)
    gateway = FaultyGateway(DeterministicGateway(), fault, environ=environ)
    with _sandbox_app(gateway) as (app, conversation):
        conversation_id = conversation["id"]
        if broken:
            _break_before_the_model_call(app)
        violations: List[str] = []
        timed_out = 0
        timed_out_turns: set = set()
        recovery_seconds = 0.0
        result: Dict[str, Any] = {}
        succeeded = False
        # The seed decides how many calls fail, so the retry budget follows the
        # fault instead of being a magic number that fits one seed.
        for _attempt in range(fault.fail_calls + 1):
            attempt_started = time.monotonic()
            try:
                result = app.post_message(conversation_id, {"text": "Are you there?"})
            except TimeoutError:
                timed_out += 1
                failed_rows = _rows(app, conversation_id)
                failed_users = [
                    row for row in failed_rows if row.get("role") == "user"
                ]
                if failed_users:
                    timed_out_turns.add(int(failed_users[-1]["turn"]))
                lingering = [
                    row for row in failed_rows if row.get("role") == "assistant"
                ]
                if lingering:
                    violations.append(
                        f"a timed-out turn left {len(lingering)} assistant row(s)"
                    )
                if any(row.get("text") == "" for row in lingering):
                    violations.append("an empty assistant reply was persisted")
            except Exception as error:  # a wrong exception type is a violation
                violations.append(
                    f"the injected timeout surfaced as {type(error).__name__}: {error}"
                )
                break
            else:
                succeeded = True
                recovery_seconds = max(0.0, time.monotonic() - attempt_started)
                break

        rows = _rows(app, conversation_id)
        if succeeded and wrong_assistant_turn and timed_out_turns:
            # Test mutant: the ghost row lands on a turn that already timed out.
            _move_assistant_rows(app, conversation_id, min(timed_out_turns))
            rows = _rows(app, conversation_id)
        if succeeded and duplicate_user_turn:
            # Test mutant: a second user row claims a turn that already exists.
            users_seen = [row for row in rows if row.get("role") == "user"]
            if users_seen:
                app._append_message(
                    conversation_id,
                    "user",
                    str(users_seen[-1].get("text") or ""),
                    int(users_seen[-1]["turn"]),
                )
                rows = _rows(app, conversation_id)

        if succeeded and truncate_assistant_reply:
            # Test mutant: the app persists a three-character prefix and reports
            # that same prefix, so a check against the response would pass. The
            # invariant has to compare the row to the gateway's full reply.
            prefix = str(result.get("reply") or "")[:3]
            rewritten = []
            for row in rows:
                row = dict(row)
                if row.get("role") == "assistant":
                    row["text"] = prefix
                rewritten.append(row)
            app.repo.replace_messages(conversation_id, rewritten)
            result["reply"] = prefix
            rows = _rows(app, conversation_id)

        users = [row for row in rows if row.get("role") == "user"]
        user_turns = [row.get("turn") for row in users]
        assistants = [row for row in rows if row.get("role") == "assistant"]
        assistant_turns = [row.get("turn") for row in assistants]
        expected_users = fault.fail_calls + 1 if succeeded else timed_out
        if not succeeded:
            timed_out_turns = set(user_turns)

        if len(users) != len(set(user_turns)):
            violations.append("two user rows share one turn")
        if len(users) != expected_users:
            violations.append(f"expected {expected_users} user row(s), found {len(users)}")
        for turn in sorted(set(assistant_turns) & timed_out_turns):
            violations.append(
                f"an assistant row was persisted for timed-out turn {turn}"
            )
        if succeeded:
            if len(assistants) != 1:
                violations.append(
                    f"a completed turn left {len(assistants)} assistant row(s)"
                )
            else:
                completed_turn = users[-1].get("turn") if users else None
                assistant_turn = assistants[0].get("turn")
                if assistant_turn != completed_turn:
                    violations.append(
                        "the completed assistant row is on turn "
                        f"{assistant_turn}, not the successful user turn "
                        f"{completed_turn}"
                    )
            expected_reply = gateway.replies[-1] if gateway.replies else None
            for row in assistants:
                if expected_reply is None or row.get("text") != expected_reply:
                    violations.append(
                        "an assistant row carries text that is not the "
                        "completed reply"
                    )
                    break
        elif assistants:
            violations.append("a failed run persisted an assistant reply")
        if fault.partial_chunks or gateway.partial_streams:
            violations.append(
                "the scenario does not stream, but a partial chunk was produced"
            )
        if gateway.calls < 2 or gateway.errors < 1:
            violations.append(
                f"the fault was not exercised ({gateway.calls} call(s), "
                f"{gateway.errors} error(s))"
            )
        if not succeeded:
            violations.append("no turn completed, so the scenario proved nothing")
        # A user turn counts as completed only when it is not one of the turns
        # the fault killed; complete turns are the assistant rows on those.
        completed_user_turns = set(user_turns) - timed_out_turns
        complete_turns = sum(
            1 for turn in assistant_turns if turn in completed_user_turns
        )
        exercised = dict(
            gateway.exercised,
            messages_total=len(rows),
            user_rows=len(users),
            assistant_rows=len(assistants),
            complete_turns=complete_turns,
            failed_attempts=timed_out,
            timed_out_turns=sorted(timed_out_turns),
            partial_chunks=fault.partial_chunks,
        )
        return ScenarioReport(
            scenario="model_timeout_no_duplicate_turn",
            seed=seed,
            ok=not violations,
            invariants=list(INVARIANTS),
            violations=violations,
            exercised=exercised,
            parameters=fault.as_dict(),
            recovery_seconds=recovery_seconds,
            duration_seconds=max(0.0, time.monotonic() - started),
        )


def db_failure_no_lost_event(
    seed: int = 0,
    *,
    broken: bool = False,
    environ: Optional[Environ] = None,
) -> ScenarioReport:
    """A repository failure must leave the outbox event pending, not consume it.

    The first dispatch fails at the seeded point (claim or commit). The event is
    then read back: it must still be pending, and the retry must deliver it
    exactly once. With ``broken`` the failed row is marked published even though
    the handler never ran, which is the lost-event regression the scenario has
    to catch.
    """

    from .outbox import Dispatcher
    from .repository import SqliteRepository

    started = time.monotonic()
    fault = repository_fault_for_seed(seed)
    if broken:
        # The lost-event twin is the claim failure: nothing was delivered and
        # the row is dropped, so the retry has nothing to recover.
        fault = RepositoryFault(method="claim_outbox_events", fail_calls=1)
    violations: List[str] = []
    pending_after_failure: List[Dict[str, Any]] = []
    pending_after_retry: List[Dict[str, Any]] = []
    delivered: List[str] = []
    first_error = ""
    retry_result = 0
    recovery_seconds = 0.0
    with tempfile.TemporaryDirectory(prefix="lares-chaos-") as root:
        repo = SqliteRepository(os.path.join(root, "lares.db"))
        proxy = FaultyRepository(repo, fault, environ=environ)

        def handler(event: Dict[str, Any]) -> None:
            delivered.append(str(event["id"]))

        # A deterministic clock lets the retry outlive the first claim's lease
        # without sleeping; the outbox row is stamped before it.
        clock = {"now": 1000.0}
        dispatcher = Dispatcher(
            proxy,
            {"chaos.event": handler},
            tenant_id="chaos",
            consumer="chaos",
            backoff=0.0,
            lease_seconds=60.0,
            now=lambda: clock["now"],
        )
        try:
            stored = repo.append_outbox_event(
                {
                    "type": "chaos.event",
                    "tenant_id": "chaos",
                    "occurred_at": 1.0,
                    "payload": {"user_id": "u1"},
                }
            )
            event_id = str(stored["id"])
            try:
                dispatcher.run_once()
            except OSError as error:
                first_error = str(error)
            else:
                violations.append("the injected database failure did not land")
            pending_after_failure = repo.list_outbox_events(
                tenant_id="chaos", limit=10
            )
            if not pending_after_failure:
                violations.append("the failed event was consumed, not retried")
            if broken:
                # Test mutant: a live lease is marked published even though the
                # handler never ran. The retry has nothing to deliver, so the
                # scenario must go red on the lost event.
                repo.claim_outbox_events(
                    "chaos", 1, 60.0, now=clock["now"], tenant_id="chaos"
                )
                repo.complete_outbox_event("chaos", event_id, now=clock["now"])
            clock["now"] += 120.0
            retry_started = time.monotonic()
            try:
                retry_result = dispatcher.run_once()
            except Exception as error:
                violations.append(
                    f"the retry raised {type(error).__name__}: {error}"
                )
            else:
                recovery_seconds = max(0.0, time.monotonic() - retry_started)
            pending_after_retry = repo.list_outbox_events(
                tenant_id="chaos", limit=10
            )
            if pending_after_retry:
                violations.append(
                    f"{len(pending_after_retry)} outbox event(s) still pending"
                )
            if len(delivered) != 1:
                violations.append(
                    f"the event was delivered {len(delivered)} time(s), not once"
                )
        finally:
            repo.close()
    if proxy.calls < 1 or proxy.errors < 1:
        violations.append(
            f"the fault was not exercised ({proxy.calls} call(s), "
            f"{proxy.errors} error(s))"
        )
    exercised = dict(
        proxy.exercised,
        outbox_events=1,
        pending_after_failure=len(pending_after_failure),
        pending_after_retry=len(pending_after_retry),
        delivered=len(delivered),
        delivery_calls=retry_result,
        fault_point=fault.method,
        first_error=first_error,
    )
    return ScenarioReport(
        scenario="db_failure_no_lost_event",
        seed=seed,
        ok=not violations,
        invariants=list(INVARIANTS)
        + ["no_lost_outbox_event", "delivered_exactly_once"],
        violations=violations,
        exercised=exercised,
        parameters=fault.as_dict(),
        recovery_seconds=recovery_seconds,
        duration_seconds=max(0.0, time.monotonic() - started),
    )


SCENARIOS: Dict[str, Callable[..., ScenarioReport]] = {
    "model_timeout_no_duplicate_turn": model_timeout_no_duplicate_turn,
    "db_failure_no_lost_event": db_failure_no_lost_event,
}


def _bad(name: str, seed: int, reason: str, elapsed: float) -> ScenarioReport:
    return ScenarioReport(name, seed, False, violations=[reason], duration_seconds=elapsed)


def run(
    scenario: Optional[str] = None,
    *,
    seed: int = 0,
    broken: bool = False,
    environ: Optional[Environ] = None,
    timeout: float = SCENARIO_TIMEOUT_SECONDS,
) -> List[ScenarioReport]:
    """Run the named scenario, or all of them, each under a hard time bound."""

    names = [scenario] if scenario else sorted(SCENARIOS)
    unknown = [name for name in names if name not in SCENARIOS]
    if unknown:
        raise ChaosViolation(
            "unknown chaos scenario: {} (choose from {})".format(
                ", ".join(unknown), ", ".join(sorted(SCENARIOS))
            )
        )
    return [
        _run_bounded(SCENARIOS[name], name, seed, broken, environ, timeout)
        for name in names
    ]


def _run_bounded(
    function: Callable[..., ScenarioReport],
    name: str,
    seed: int,
    broken: bool,
    environ: Optional[Environ],
    timeout: float,
) -> ScenarioReport:
    """Bound one scenario, so a hang fails the job instead of stalling it."""

    box: Dict[str, Any] = {}

    def target() -> None:
        try:
            box["report"] = function(seed, broken=broken, environ=environ)
        except (ChaosGuardError, ChaosViolation) as error:
            box["guard"] = error  # a configuration problem is not a verdict
        except BaseException as error:  # reported, never raised from a thread
            box["error"] = error

    worker = threading.Thread(target=target, name="chaos-" + name, daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(timeout)
    elapsed = max(0.0, time.monotonic() - started)
    if "guard" in box:
        raise box["guard"]
    if worker.is_alive():
        return _bad(name, seed, f"scenario exceeded its {timeout:.0f}s bound", elapsed)
    if "error" in box:
        error = box["error"]
        return _bad(name, seed, f"scenario raised {type(error).__name__}: {error}", elapsed)
    return box["report"]


def report_document(reports: Sequence[ScenarioReport], *, seed: int) -> Dict[str, Any]:
    """The artifact a nightly job publishes."""

    return {
        "ok": all(report.ok for report in reports),
        "seed": seed,
        "scenarios": [report.as_dict() for report in reports],
    }
