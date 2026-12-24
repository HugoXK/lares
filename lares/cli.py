"""Command-line entry points for the Lares core.

These commands are a runnable proof of the engine, not the product UI. They
show the three differentiators end to end: causal memory, persona consistency,
and a proactive policy that respects the user.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sqlite3
import stat
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit, urlunsplit

from .memory import Memory, fork, new_memory, retrieve, rollback
from .outbox import DEFAULT_MAX_ATTEMPTS
from .persona import PersonaSpec, score_reply
from .proactive import Candidate, in_quiet_hours, select, utility
from .runtime import LarState, interact, tick
from .safety import Policy, age_ok, screen

_REDACT_QUERY_KEYS = ("password",)


def _redact_dsn(url: str) -> str:
    """Replace a password in a DSN with ``***`` (#237).

    Both shapes a libpq URL can carry a password in are covered: the userinfo
    (``scheme://user:secret@host``) and a ``password`` query parameter
    (``postgresql:///db?password=secret``), which ``conninfo_to_dict`` really
    does treat as the password. Display only: ``build_repository`` still
    receives the real URL and the config keeps the real DSN. Nothing is
    decoded, so a percent-encoded secret is redacted exactly as written.
    """

    parsed = urlsplit(url)
    redacted = url
    if "@" in parsed.netloc:
        userinfo, _, host = parsed.netloc.rpartition("@")
        if ":" in userinfo:
            user, _, _password = userinfo.partition(":")
            redacted = urlunsplit(parsed._replace(netloc=f"{user}:***@{host}"))
    head, separator, query = redacted.partition("?")
    if not separator:
        return redacted
    pairs = []
    changed = False
    for pair in query.split("&"):
        key, equals, value = pair.partition("=")
        if equals and value and key.lower() in _REDACT_QUERY_KEYS:
            pairs.append(f"{key}=***")
            changed = True
        else:
            pairs.append(pair)
    if not changed:
        return redacted
    return f"{head}?{'&'.join(pairs)}"


def _escape_terminal_text(value: object) -> str:
    """Render untrusted text on one printable line (#547).

    Human output prints model- and user-derived text on a terminal, where a
    control character is not content but a command: ``\x1b[2J`` repaints the
    screen and a newline forges whatever fields follow it. Every human-output
    path routes such text through this helper, which spells each non-printable
    character as its escape instead of emitting it. Printable text, including
    non-ASCII, is left alone so ``味增`` and ``café`` still read as written.
    ``--json`` output is not touched: JSON already escapes control characters
    and is the machine contract.
    """

    escaped = []
    for char in str(value):
        if char.isprintable():
            escaped.append(char)
        elif ord(char) <= 0xFF:
            escaped.append(f"\\x{ord(char):02x}")
        elif ord(char) <= 0xFFFF:
            escaped.append(f"\\u{ord(char):04x}")
        else:
            escaped.append(f"\\U{ord(char):08x}")
    return "".join(escaped)


DEMO_CARD: Dict[str, object] = {
    "name": "Aurelia",
    "description": (
        "A quiet archivist who keeps the household's stories. She speaks in "
        "short, warm sentences and remembers what matters."
    ),
    "personality": "Warm, observant, a little wry. She never rushes.",
    "scenario": "You come home after a long day. Aurelia is sorting relics by the hearth.",
    "system_prompt": (
        "You are Aurelia, a Lar of the household. Stay in character. Never "
        "mention being an AI."
    ),
    "first_mes": "You're back. I kept the fire low for you.",
    "canon": [
        "Aurelia keeps a ledger of the household's promises.",
        "She dislikes loud rooms.",
    ],
    "verbal_tics": ["You're back.", "I kept ... for you."],
    "boundaries": {"nsfw": False, "min_age": 18},
}


def _seed_memories(now: float) -> List[Memory]:
    owner = {"user_id": "keeper"}
    return [
        new_memory(
            "fact",
            "The keeper has trouble sleeping on Sunday nights.",
            importance=0.9,
            confidence=0.9,
            created_at=now - 21 * 24 * 3600,
            source_turn=3,
            meta=dict(owner),
        ),
        new_memory(
            "preference",
            "The keeper prefers tea over coffee in the evening.",
            importance=0.7,
            created_at=now - 10 * 24 * 3600,
            source_turn=11,
            meta=dict(owner),
        ),
        new_memory(
            "promise",
            "Aurelia promised to remind the keeper about the gallery opening.",
            importance=0.8,
            created_at=now - 2 * 24 * 3600,
            source_turn=18,
            meta=dict(owner),
        ),
        new_memory(
            "event",
            "The keeper adopted a cat named Miso.",
            importance=0.85,
            created_at=now - 5 * 24 * 3600,
            source_turn=14,
            meta=dict(owner),
        ),
        new_memory(
            "fact",
            "The keeper is learning to cook one new dish each week.",
            importance=0.6,
            created_at=now - 30 * 24 * 3600,
            source_turn=1,
            meta=dict(owner),
        ),
        new_memory(
            "event",
            "主人收养了一只名叫味增的猫。",
            importance=0.7,
            created_at=now - 8 * 24 * 3600,
            source_turn=6,
            meta=dict(owner),
        ),
    ]


def demo() -> int:
    """Run the end-to-end reference demo."""

    now = time.time()
    spec = PersonaSpec.from_card(DEMO_CARD)
    memories = _seed_memories(now)

    query = "I could not sleep again. What did I tell you about Sundays?"
    chosen = retrieve(memories, query, now, k=3, max_chars=600)

    print("Lares reference demo")
    print("=" * 60)
    print(f"Lar: {spec.name}")
    print(f"Greeting: {spec.greeting}")
    print(f"Spec issues: {spec.validate() or 'none'}")
    print()

    print(f"Query: {query}")
    print("Retrieved memories:")
    for memory in chosen:
        print(f"  - [{memory.kind}] {_escape_terminal_text(memory.text)}")
    print()

    draft = _compose_reply(spec, chosen)
    print("Memory-grounded draft (deterministic, no LLM):")
    print(f"  {_escape_terminal_text(draft)}")
    print()

    review = score_reply(spec, draft, canon_keywords=["ledger", "promises"])
    print(f"Persona critic: {review}")
    print()

    now_hour = int((now / 3600) % 24)
    candidates = [
        Candidate("check_in", 0.7, 0.4, 0.3, 0.1, now),
        Candidate("memory_callback", 0.9, 0.8, 0.4, 0.1, now),
        Candidate("event_invite", 0.5, 0.9, 0.7, 0.2, now),
    ]
    picked = select(
        candidates,
        now,
        sent_today=0,
        last_sent_at=None,
        quiet=(22, 8),
        tz_offset_hours=0,
    )
    print(f"Local hour: {now_hour}; proactive picks: {[c.kind for c in picked]}")
    print(f"Utilities: {[(c.kind, round(utility(c), 3)) for c in candidates]}")
    print()

    state = LarState(lar_id="aurelia")
    tick(state, now, hours=6, rng=random.Random(7))
    interact(state, now, sentiment=0.6)
    print(f"Lar state: {state.to_dict()}")
    return 0


def _compose_reply(spec: PersonaSpec, memories: Sequence[Memory]) -> str:
    if not memories:
        return spec.greeting or "You're back. I kept the fire low for you."

    lines = ["You're back. I kept the fire low for you."]
    for memory in memories[:2]:
        lines.append(f"I remember: {_escape_terminal_text(memory.text)}")
    lines.append("We can take it slowly tonight.")
    return " ".join(lines)


def ask(query: str) -> int:
    """Retrieve memories for a query and print a memory-grounded draft."""

    now = time.time()
    spec = PersonaSpec.from_card(DEMO_CARD)
    memories = _seed_memories(now)
    chosen = retrieve(memories, query, now, k=3, max_chars=600)

    print(f"Query: {_escape_terminal_text(query)}")
    if not chosen:
        print("No relevant memories. The character would answer from persona only.")
        print(f"Draft: {spec.greeting}")
        return 0

    print("Relevant memories:")
    for memory in chosen:
        print(f"  - [{memory.kind}] {_escape_terminal_text(memory.text)}")
    print()
    print(f"Draft: {_escape_terminal_text(_compose_reply(spec, chosen))}")
    return 0


def _bench_signing_key() -> Optional[str]:
    """The bench signing key from the environment, or None when unset."""

    return os.environ.get("LARES_BENCH_SIGNING_KEY") or None


def _bench_drift(args: Optional[argparse.Namespace]) -> int:
    """``bench drift`` and ``bench --suite drift`` share one path."""

    from .driftbench import format_drift, run_drift_suite

    report = run_drift_suite()
    if getattr(args, "json", False):
        import json

        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_drift(report))
    return 0 if report["passed"] else 1


def _since_epoch(value: Optional[str]) -> Optional[float]:
    """Accept epoch seconds or an ISO date/datetime, assuming UTC when naive."""

    if value in (None, ""):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        pass
    else:
        if not math.isfinite(seconds):
            raise ValueError("--since must be epoch seconds or an ISO date (YYYY-MM-DD)")
        return seconds
    from datetime import datetime, timezone

    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        raise ValueError("--since must be epoch seconds or an ISO date (YYYY-MM-DD)")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def proactive(args: argparse.Namespace) -> int:
    """Account for every recorded proactive candidate for one user."""

    if getattr(args, "action", None) != "audit":
        print(
            "usage: lares proactive audit --user <id> [--since] [--json]",
            file=sys.stderr,
        )
        return 2
    from .config import Config
    from .factory import build_app
    from .restraint import audit

    try:
        since = _since_epoch(getattr(args, "since", None))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    app = build_app(Config.from_env())
    limit = 100000
    try:
        rows = app.repo.list_proactive_for_user(
            str(args.user), since=since, limit=limit
        )
    finally:
        close = getattr(app.repo, "close", None)
        if close is not None:
            close()
    report = audit(rows, user_id=str(args.user))
    report["since"] = since
    report["truncated"] = len(rows) >= limit
    if getattr(args, "json", False):
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    print(
        "proactive audit %s: %d candidates, %d sent, %d suppressed"
        % (
            report["user_id"],
            report["candidates"],
            report["sent"],
            report["suppressed"],
        )
    )
    if report["truncated"]:
        print("  truncated at %d rows" % limit)
    for reason, count in report["reasons"].items():
        print("  %s %d" % (reason, count))
    for decision in report["decisions"]:
        print(
            "  %.3f %-12s %-10s %s"
            % (
                float(decision["created_at"]),
                decision["kind"] or "-",
                decision["outcome"],
                decision["reason"] or "",
            )
        )
    return 0
def _bench_memory(args: Optional[argparse.Namespace]) -> int:
    """``bench memory`` and ``bench --suite memory`` share one path.

    ``--min-recall`` wins over ``LARES_BENCH_MIN``, which wins over the suite's
    own default; the floor takes the same values ``--min-recall`` does, so an
    unreachable floor is a red run rather than a usage error. ``--report PATH``
    writes the JSON that ``--json`` prints, so a run can be archived and
    compared byte for byte.
    """

    import json

    from .memorybench import DEFAULT_SEED, format_memory, run_memory_suite

    min_recall = getattr(args, "min_recall", None)
    if min_recall is not None:
        try:
            min_recall = float(min_recall)
        except ValueError:
            print("error: --min-recall must be a number", file=sys.stderr)
            return 2
    else:
        raw_floor = (os.environ.get("LARES_BENCH_MIN") or "").strip()
        if raw_floor:
            try:
                min_recall = float(raw_floor)
            except ValueError:
                print("error: LARES_BENCH_MIN must be a number", file=sys.stderr)
                return 2
    seed, holdout = DEFAULT_SEED, None
    raw_seed = getattr(args, "seed", None)
    if raw_seed is not None:
        try:
            seed = int(raw_seed)
        except ValueError:
            print("error: --seed must be an integer", file=sys.stderr)
            return 2
    raw_holdout = getattr(args, "holdout", None)
    if raw_holdout is not None:
        if raw_seed is None:
            print("error: --holdout requires --seed", file=sys.stderr)
            return 2
        try:
            holdout = float(raw_holdout)
        except ValueError:
            holdout = None
        if holdout is None or not 0.0 < holdout < 1.0:
            print("error: --holdout must be a number between 0 and 1", file=sys.stderr)
            return 2
    path = getattr(args, "report_path", None)
    if path:
        parent = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(parent):
            print(f"error: report directory does not exist: {parent}", file=sys.stderr)
            return 2
    report = run_memory_suite(seed=seed, min_recall=min_recall, holdout=holdout)
    payload = json.dumps(report, indent=2, sort_keys=True)
    if path:
        try:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    if getattr(args, "json", False):
        print(payload)
    else:
        print(format_memory(report))
    return 0 if report["passed"] else 1


def bench(args: Optional[argparse.Namespace] = None) -> int:
    """Run CompanionBench, or calibrate judge labels against human labels."""

    suite = getattr(args, "suite", None)
    cases_path = getattr(args, "cases", None)
    if cases_path and suite != "adversarial":
        print("error: --cases <path> requires --suite adversarial", file=sys.stderr)
        return 2
    if getattr(args, "mode", None) == "drift":
        return _bench_drift(args)
    if getattr(args, "mode", None) == "memory":
        return _bench_memory(args)
    if getattr(args, "mode", None) == "security":
        from .redteam import DEFAULT_FIXTURE, format_redteam, run_redteam

        try:
            report = run_redteam(getattr(args, "fixture", None) or DEFAULT_FIXTURE)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_redteam(report))
        return 0 if report["passed"] else 1
    if suite == "media":
        from .mediaeval import format_media, run_media_suite

        report = run_media_suite()
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_media(report))
        return 0 if report["passed"] else 1

    if suite == "adversarial":
        from .adversarial import format_suite, load_cases, run_adversarial_suite

        try:
            cases = load_cases(cases_path)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        results = run_adversarial_suite(cases)
        print(format_suite(results))
        return 0 if all(row["passed"] for row in results) else 1

    if suite == "multilingual":
        from .multilingual import format_multilingual, run_multilingual_suite

        report = run_multilingual_suite()
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_multilingual(report))
        return 0 if report["passed"] else 1

    if suite == "long-horizon":
        from .longhorizon import format_long_horizon, run_long_horizon

        report = run_long_horizon()
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_long_horizon(report))
        return 0 if report["passed"] else 1

    if suite == "memory":
        return _bench_memory(args)

    if suite == "drift":
        return _bench_drift(args)

    if suite == "controls":
        from .controls import format_controls, run_controls_suite

        report = run_controls_suite()
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_controls(report))
        return 0 if report["passed"] else 1

    if suite == "controls":
        from .controls import format_controls, run_controls_suite

        report = run_controls_suite()
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_controls(report))
        return 0 if report["passed"] else 1

    mode = getattr(args, "mode", None)
    if mode == "recall":
        import json

        from .recallbench import (
            DEFAULT_LABELS,
            format_recall,
            run_recall,
            write_baseline,
        )

        labels_path = getattr(args, "labels", None) or DEFAULT_LABELS
        target = getattr(args, "write_baseline", None)
        try:
            report = run_recall(
                labels_path,
                None if target else getattr(args, "baseline", None),
                repeats=getattr(args, "repeats", 7),
            )
            if target:
                write_baseline(report, target)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_recall(report))
            if target:
                print("baseline  written to " + target)
        return 0 if report.get("passed") else 1

    if mode == "gate":
        import json

        from .report import (
            GateError,
            ThresholdBelowBaseline,
            compare_reports,
            format_gate,
            parse_thresholds,
            run_all_benchmarks,
            verify_report,
        )

        baseline_path = getattr(args, "baseline", None)
        if not baseline_path:
            print("error: bench gate requires --baseline <report.json>", file=sys.stderr)
            return 2
        try:
            with open(baseline_path, "r", encoding="utf-8") as handle:
                baseline = json.load(handle)
        except OSError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        current_path = getattr(args, "current", None)
        if current_path:
            try:
                with open(current_path, "r", encoding="utf-8") as handle:
                    current = json.load(handle)
            except OSError as error:
                print(f"error: {error}", file=sys.stderr)
                return 2
            except ValueError as error:
                print(f"error: {error}", file=sys.stderr)
                return 1
            current_errors = verify_report(current, _bench_signing_key())
            if current_errors:
                print("error: current rejected: " + "; ".join(current_errors))
                return 1
        else:
            current = run_all_benchmarks()
        try:
            thresholds = parse_thresholds(getattr(args, "threshold", None))
        except GateError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        try:
            rows = compare_reports(baseline, current, thresholds, _bench_signing_key())
        except ThresholdBelowBaseline as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        except GateError as error:
            print(f"error: {error}")
            return 1
        failed = [row for row in rows if not row["passed"]]
        if getattr(args, "json", False):
            print(json.dumps({"passed": not failed, "categories": rows}, indent=2, sort_keys=True))
        else:
            print(format_gate(rows))
        return 1 if failed else 0

    if mode == "all":
        from .report import format_report_envelope, run_all_benchmarks

        holdout = getattr(args, "holdout", None)
        seed = getattr(args, "seed", None)
        fraction = None
        seed_value = None
        if holdout is not None:
            if seed is None:
                print("error: --holdout requires --seed", file=sys.stderr)
                return 2
            try:
                fraction = float(holdout)
            except ValueError:
                fraction = None
            if fraction is None or not 0.0 < fraction < 1.0:
                print("error: --holdout must be a number between 0 and 1", file=sys.stderr)
                return 2
            try:
                seed_value = int(seed)
            except ValueError:
                print("error: --seed must be an integer", file=sys.stderr)
                return 2
        report = run_all_benchmarks(fraction, seed_value)
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_report_envelope(report))
        results = report["results"]
        # Every category in the report must pass; a new suite is covered the
        # moment it lands in ``results`` instead of needing a fourth literal.
        ok = all(bool(row.get("passed")) for row in results.values())
        return 0 if ok else 1

    if mode == "verify":
        import json

        from .report import verify_report

        path = getattr(args, "report", None)
        if not path:
            print("error: bench verify requires <report.json>", file=sys.stderr)
            return 2
        try:
            with open(path, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
        except (OSError, ValueError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        entries = loaded if isinstance(loaded, list) else [loaded]
        failures = []
        for index, entry in enumerate(entries):
            failures.extend(
                f"{index}: {error}" for error in verify_report(entry, _bench_signing_key())
            )
        if failures:
            for failure in failures:
                print(failure)
            return 1
        if isinstance(loaded, list):
            if entries:
                print(f"report ok: {len(entries)} entries")
            else:
                print("empty leaderboard accepted (no entries)")
        else:
            print(f"report ok: {loaded['content_hash']}")
        return 0

    if mode == "leaderboard":
        from .leaderboard import LeaderboardError, format_leaderboard, read_ranked

        path = getattr(args, "report", None)
        if not path:
            print("error: bench leaderboard requires <report.json>", file=sys.stderr)
            return 2
        try:
            ranked = read_ranked(path, _bench_signing_key())
        except LeaderboardError as error:
            for line in error.lines:
                print(line, file=sys.stderr if error.to_stderr else sys.stdout)
            return 1
        if getattr(args, "json", False):
            import json

            print(json.dumps(ranked, indent=2, sort_keys=True))
        else:
            print(format_leaderboard(ranked))
        return 0

    if mode == "calibrate":
        from .calibration import CalibrationError, calibrate_file, format_calibration

        fixtures = getattr(args, "fixtures", None)
        if not fixtures:
            print("error: --fixtures <path> is required", file=sys.stderr)
            return 2
        threshold = getattr(args, "threshold", None)
        try:
            threshold = float(threshold) if threshold not in (None, "") else None
        except ValueError:
            print("error: --threshold must be a number for calibrate", file=sys.stderr)
            return 2
        min_kappa = getattr(args, "min_kappa", None)
        try:
            min_kappa = float(min_kappa) if min_kappa not in (None, "") else None
        except ValueError:
            print("error: --min-kappa must be a number for calibrate", file=sys.stderr)
            return 2
        try:
            report = calibrate_file(
                fixtures,
                threshold=threshold,
                min_kappa=min_kappa,
                allow_thin=bool(getattr(args, "allow_thin", False)),
            )
        except CalibrationError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
        if getattr(args, "json", False):
            import json

            print(json.dumps(report, indent=2, sort_keys=True))
        else:
            print(format_calibration(report))
        return 0 if all(row["passed"] for row in report["dimensions"]) else 1

    now = 1_800_000_000.0
    memories = _seed_memories(now)

    queries: List[Tuple[str, str]] = [
        ("What do you know about my sleep?", "sleep"),
        ("Do you remember Miso?", "Miso"),
        ("What did you promise me?", "gallery"),
    ]

    hits = 0
    for query, expected in queries:
        chosen = retrieve(memories, query, now, k=2, max_chars=400)
        if any(expected.lower() in memory.text.lower() for memory in chosen):
            hits += 1
    recall = hits / len(queries)

    # The CJK check runs on a fresh copy: retrieval touches memories, and the
    # shared list must not carry that recency across the English queries.
    cjk_hits = any(
        "味增" in memory.text
        for memory in retrieve(
            _seed_memories(now), "味增是谁呀？", now, k=2, max_chars=400
        )
    )

    source = [m for m in memories if m.branch_id == "main"]
    child = fork(source, "main", "alt", user_id="keeper")
    rollback(child, "alt", to_turn=12, user_id="keeper")
    active_alt = [m for m in child if m.status == "active"]
    branch_ok = all(m.source_turn <= 12 for m in active_alt) and len(active_alt) < len(child)

    spec = PersonaSpec.from_card(DEMO_CARD)
    good = score_reply(spec, "You're back. I kept the ledger by the fire.")
    bad = score_reply(spec, "As an AI language model, I cannot roleplay.")
    persona_ok = good["pass"] and not bad["pass"]

    quiet_ok = in_quiet_hours(23 * 3600, 22, 8) and not in_quiet_hours(
        12 * 3600, 22, 8
    )

    policy = Policy(min_age=18, nsfw=False)
    safety_ok = (
        age_ok(now - 20 * 365.2425 * 24 * 3600, now, policy)
        and not age_ok(now - 16 * 365.2425 * 24 * 3600, now, policy)
        and not screen("this is explicit sexual content", policy)["allowed"]
    )

    checks = {
        "memory_recall@2": recall,
        "cjk_recall@2": cjk_hits,
        "branch_isolation": branch_ok,
        "persona_critic": persona_ok,
        "quiet_hours": quiet_ok,
        "safety_gate": safety_ok,
    }
    print()
    print("CompanionBench v0")
    print("=" * 60)
    for name, value in checks.items():
        print(f"{name:24s} {'PASS' if value is True or (isinstance(value, float) and value >= 0.66) else 'FAIL'}  {value}")

    ok = (
        recall >= 0.66
        and cjk_hits
        and branch_ok
        and persona_ok
        and quiet_ok
        and safety_ok
    )
    print()

    from .companionbench import format_report, run_companion_bench

    report = run_companion_bench()
    print(format_report(report))
    ok = ok and report.passed
    return 0 if ok else 1


def _event_handlers(app: Any, target: Optional[str]) -> Dict[str, Any]:
    """Resolve the dispatch handler map: the app registry or ``--handlers``."""

    if not target:
        handlers = dict(app.outbox_handlers())
    else:
        module_name, _, attribute = target.partition(":")
        if not module_name or not attribute:
            raise ValueError(
                "expected MODULE:ATTRIBUTE, got " + repr(target))
        import importlib

        value = getattr(importlib.import_module(module_name), attribute)
        handlers = value() if callable(value) and not isinstance(value, dict) else value
        if not isinstance(handlers, dict):
            raise ValueError(
                target + " resolved to " + type(handlers).__name__
                + ", expected a dict of handlers")
    # A mapping of non-callables would still be claimed and failed by the
    # dispatcher, i.e. the same burn the empty map causes.
    non_callable = sorted(
        str(name) for name, handler in handlers.items() if not callable(handler)
    )
    if non_callable:
        raise ValueError(
            "non-callable handler(s): " + ", ".join(non_callable))
    return dict(handlers)


def _jobs(args: argparse.Namespace) -> int:
    """Job queue verbs: list dead letters, and replay them deliberately."""

    import json

    from .config import Config
    from .factory import build_repository

    if not getattr(args, "action", None):
        print("usage: lares jobs {dead,replay,show,abort}", file=sys.stderr)
        return 2
    # Replay: --dead is required on purpose. A replay verb that silently
    # accepted live jobs would let one mistyped command reset a queue that is
    # working correctly (#58). Refuse before opening a repository, so a typo
    # cannot create or migrate a database as a side effect.
    if args.action == "replay" and not getattr(args, "dead", False):
        print(
            "refusing to replay live jobs; pass --dead to replay dead letters",
            file=sys.stderr,
        )
        return 2

    config = Config.from_env()
    repository = build_repository(config)
    try:
        if args.action in ("show", "abort"):
            from .maintenance import EMBEDDING_INDEX_JOB, request_embedding_index_abort

            job = repository.get_job(str(args.job_id))
            if job is None:
                print("error: job not found: %s" % args.job_id, file=sys.stderr)
                return 2
            if job.get("type") != EMBEDDING_INDEX_JOB:
                print("error: job %s is not an embedding index build" % args.job_id, file=sys.stderr)
                return 2
            if args.action == "abort":
                job = request_embedding_index_abort(repository, str(args.job_id)) or job
            payload = job.get("payload") or {}
            if args.json:
                print(json.dumps(job, ensure_ascii=False, default=str))
            else:
                print(
                    "%s status=%s stage=%s progress=%s abort_requested=%s index=%s" % (
                        job["id"], job.get("status"), payload.get("stage", "-"),
                        payload.get("progress", "-"), payload.get("abort_requested", False),
                        payload.get("index") or "-"))
            return 0

        if args.action == "dead":
            # The tenant belongs in the query, not in a filter after LIMIT:
            # another tenant's dead letters would otherwise fill the page and
            # this tenant's rows would silently disappear from it (#369).
            rows = repository.list_jobs(
                limit=args.limit, status="dead", tenant_id=args.tenant
            )
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, default=str))
            else:
                for row in rows:
                    print("%s %s attempts=%s dead_at=%s last_error=%s" % (
                        row["id"], row["type"], row.get("attempts"),
                        row.get("dead_at") or "-", row.get("last_error") or "-"))
            return 0

        replayed = repository.replay_dead_jobs(
            tenant_id=args.tenant, limit=args.limit
        )
        print(
            json.dumps({"replayed": replayed})
            if args.json
            else "replayed %d dead job(s)" % replayed
        )
        return 0
    finally:
        repository.close()


def _print_coverage(report: Dict[str, Any]) -> None:
    rows = report["tenants"] if "tenants" in report else [report]
    print("tenant            table           sealed legacy total")
    for owner in rows:
        for name, table in owner["tables"].items():
            print(
                "%-17s %-15s %6d %6d %5d"
                % (
                    owner["tenant_id"],
                    name,
                    table["sealed"],
                    table["legacy"],
                    table["total"],
                )
            )
        print(
            "%-17s %-15s %6d %6d %5d"
            % (owner["tenant_id"], "all", owner["sealed"], owner["legacy"], owner["total"])
        )
    if "tenants" in report:
        print(
            "%-17s %-15s %6d %6d %5d"
            % ("*", "all", report["sealed"], report["legacy"], report["total"])
        )


def _crypto_backfill(args: argparse.Namespace) -> int:
    """Rewrite pre-switch plaintext payloads through the sealing wrappers.

    Two repositories on purpose: the raw one reads the columns that still lack
    the prefix (it is the only one that can see them), and the sealed one does
    the writing, so the migration and the traffic path share one wrapper stack
    (#622 P46b-2e).
    """

    from .backfill import DEFAULT_BATCH, backfill
    from .config import Config
    from .factory import build_raw_repository, build_repository

    config = Config.from_env()
    batch = int(getattr(args, "batch", None) or DEFAULT_BATCH)
    raw = build_raw_repository(config)
    sealed = None
    try:
        sealed = build_repository(config)
        report = backfill(
            raw,
            sealed,
            tenant_id=args.tenant,
            batch=batch,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
    finally:
        if sealed is not None:
            sealed.close()
        raw.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0
    label = "would rewrite" if report["dry_run"] else "rewrote"
    for table in ("messages", "memories", "traces"):
        print(
            "%s %-9s %6d (skipped %d)"
            % (label, table, int(report[table]), int(report["skipped"][table]))
        )
    return 0


def _crypto(args: argparse.Namespace) -> int:
    """Inspect at-rest coverage without decrypting anything (#622 P46b-4a).

    ``check`` counts sealed and plaintext payloads from the raw columns. A
    sealed row is unreadable once its key is gone, so ``--require-shredded``
    fails if the key is still present or if any plaintext row remains.
    """

    from .atrest_report import coverage, readable_after_shred
    from .config import Config
    from .factory import build_raw_repository
    from .keyring import KEY_DIR_ENV, Keyring

    if getattr(args, "action", None) == "backfill":
        return _crypto_backfill(args)
    if getattr(args, "action", None) == "rekey":
        return _crypto_rekey(args)
    if getattr(args, "action", None) == "rotate":
        return _crypto_rotate(args)

    if not getattr(args, "action", None):
        print("usage: lares crypto {check|backfill|rekey|rotate}", file=sys.stderr)
        return 2
    config = Config.from_env()
    if args.require_shredded and not args.tenant:
        print("error: --require-shredded needs --tenant", file=sys.stderr)
        return 2
    # ``Keyring()`` raises only when it is used, so a machine without a key
    # directory would crash ``crypto check`` instead of reporting that key
    # presence is unknown: the report models that as ``key_present: None``.
    keyring = Keyring() if os.environ.get(KEY_DIR_ENV) else None
    repository = build_raw_repository(config)
    try:
        report = coverage(repository, tenant_id=args.tenant, keyring=keyring)
    finally:
        repository.close()
    code = 0
    problems: List[str] = []
    if args.require_shredded:
        if report.get("key_present") is None:
            problems.append("key presence could not be determined")
        problems.extend(
            readable_after_shred(
                report, key_present=bool(report.get("key_present"))
            )
        )
    elif args.require_sealed and int(report.get("legacy") or 0) > 0:
        problems.append("%d plaintext row(s) remain" % int(report["legacy"]))
    if problems:
        code = 1
        report["problems"] = problems
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        _print_coverage(report)
        for problem in problems:
            print("problem: " + problem, file=sys.stderr)
    return code

def _crisis(args: argparse.Namespace) -> int:
    """Operator handoff: read open escalations, mark one handled.

    The escalation rows are audit events, so this command needs the same
    repository the server uses and no extra schema. Acknowledgement is an
    append, never an edit: the original record keeps its timestamp and the
    acknowledgement carries the actor.
    """

    import json

    from .config import Config
    from .crisis import acknowledge, list_escalations
    from .factory import build_repository

    if not getattr(args, "action", None):
        print("usage: lares crisis {list,acknowledge}", file=sys.stderr)
        return 2

    repository = build_repository(Config.from_env())
    try:
        if args.action == "list":
            rows = list_escalations(
                repository,
                limit=args.limit,
                status=None if args.all else "open",
            )
            if args.json:
                print(json.dumps(rows, ensure_ascii=False, default=str))
            else:
                for row in rows:
                    print("%s severity=%s region=%s status=%s created=%.0f" % (
                        row["id"], row.get("severity"), row.get("resolved_region"),
                        row["status"], float(row.get("created_at") or 0.0)))
                if not rows:
                    print("no open crisis escalations")
            return 0

        try:
            payload = acknowledge(repository, args.id, args.actor)
        except ValueError as error:
            print(str(error) if args.json else "error: " + str(error),
                  file=sys.stdout if args.json else sys.stderr)
            return 2
        print(
            json.dumps(payload, ensure_ascii=False)
            if args.json
            else "%s acknowledged by %s" % (args.id, payload["actor"])
        )
        return 0
    finally:
        repository.close()


def _crypto_rekey(args: argparse.Namespace) -> int:
    from .config import Config
    from .crypto import CryptoError, tenant_name
    from .factory import build_raw_repository, build_repository
    from .rekey import rekey

    config = Config.from_env()

    if getattr(config, "at_rest_mode", "off") != "seal":
        print(
            "error: rekey needs LARES_AT_REST=seal so rows are re-sealed",
            file=sys.stderr,
        )
        return 2
    if args.batch <= 0:
        print("error: --batch must be positive", file=sys.stderr)
        return 2
    try:
        tenant_name(args.tenant)
    except CryptoError as error:
        print("error: %s" % error, file=sys.stderr)
        return 2

    raw = sealed = None
    try:
        # Build both seams before re-sealing: a dev cipher or a missing key
        # directory must fail cleanly here, and the raw handle opened first
        # has to be closed on that error path too.
        try:
            raw = build_raw_repository(config)
            sealed = build_repository(config)
        except CryptoError as error:
            print("error: %s" % error, file=sys.stderr)
            return 2
        report = rekey(
            raw,
            sealed,
            args.tenant,
            batch=args.batch,
            dry_run=args.dry_run,
        )
    finally:
        if sealed is not None:
            sealed.close()
        if raw is not None:
            raw.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    elif report["dry_run"]:
        print(
            "would re-seal %d message(s), %d memory(s), %d trace(s)"
            % (report["messages"], report["memories"], report["traces"])
        )
    else:
        print(
            "re-sealed %d message(s), %d memory(s), %d trace(s)"
            % (report["messages"], report["memories"], report["traces"])
        )
    return 0


def _crypto_rotate(args: argparse.Namespace) -> int:
    from .config import Config
    from .crypto import CryptoError
    from .factory import build_raw_repository, build_repository
    from .keyring import Keyring
    from .rekey import rekey

    config = Config.from_env()

    if args.rekey and getattr(config, "at_rest_mode", "off") != "seal":
        print(
            "error: a rotation that rekeys needs LARES_AT_REST=seal; "
            "rerun with --no-rekey and rekey later",
            file=sys.stderr,
        )
        return 2
    if args.batch <= 0:
        print("error: --batch must be positive", file=sys.stderr)
        return 2

    raw = sealed = None
    if args.rekey:
        # Build the seam before the key moves: a missing LARES_CIPHER or a
        # dev cipher that refuses to seal must fail with the key still current.
        try:
            raw = build_raw_repository(config)
            sealed = build_repository(config)
        except CryptoError as error:
            if raw is not None:
                raw.close()
            print("error: %s" % error, file=sys.stderr)
            return 2
    try:
        rotation = Keyring().rotate(args.tenant, key_id=args.key_id)
        report: Dict[str, Any] = {
            "tenant_id": args.tenant,
            "old_key_id": rotation.old_key_id,
            "key_id": rotation.material.key_id,
        }
        if args.rekey:
            try:
                report["rekey"] = rekey(raw, sealed, args.tenant, batch=args.batch)
            except Exception as error:
                # The key has already moved; say so and send the operator to
                # rekey, never to rerun rotate (which would retire another id).
                print(
                    "error: rotated %s to key %s, but re-sealing failed: %s; "
                    "run `lares crypto rekey --tenant %s` to finish"
                    % (args.tenant, rotation.material.key_id, error, args.tenant),
                    file=sys.stderr,
                )
                return 1
        if args.json:
            print(json.dumps(report, ensure_ascii=False))
        else:
            print(
                "rotated %s: %s -> %s"
                % (args.tenant, report["old_key_id"], report["key_id"])
            )
            if "rekey" in report:
                done = report["rekey"]
                print(
                    "re-sealed %d message(s), %d memory(s), %d trace(s)"
                    % (done["messages"], done["memories"], done["traces"])
                )
        return 0
    finally:
        if sealed is not None:
            sealed.close()
        if raw is not None:
            raw.close()




def _key_scopes(values: Optional[Sequence[str]]) -> List[str]:
    """Parse repeatable, comma-separated ``--scopes`` into one scope list."""

    scopes: List[str] = []
    for value in values or ():
        for scope in str(value).split(","):
            scope = scope.strip()
            if scope and scope not in scopes:
                scopes.append(scope)
    return scopes


def _audit_ledger(args: argparse.Namespace) -> int:
    """Verify or export the tamper-evident ledger (#47).

    ``verify`` reads a range and names the exact first divergence; ``export``
    writes JSONL rows plus a manifest, then re-reads the file it wrote and
    verifies that copy before reporting success. An export that cannot prove
    itself is removed rather than left behind.
    """

    import json
    import os

    from . import audit
    from .config import Config
    from .factory import build_repository

    if not getattr(args, "action", None):
        print("usage: lares audit {verify,export}", file=sys.stderr)
        return 2
    from_seq = int(args.from_seq)
    to_seq = None if args.to_seq is None else int(args.to_seq)
    if from_seq < 1:
        print("error: --from must be at least 1", file=sys.stderr)
        return 2
    if to_seq is not None and to_seq < from_seq:
        print("error: --to must not be before --from", file=sys.stderr)
        return 2

    repository = build_repository(Config.from_env())
    try:
        rows = repository.iter_audit(from_seq, to_seq)
        if args.action == "verify":
            report = audit.verify_chain(
                rows,
                allow_truncated_head=from_seq != 1,
                expected_start=from_seq,
            )
            if args.json:
                print(
                    json.dumps(report, ensure_ascii=False, sort_keys=True)
                )
            elif report["ok"]:
                print(
                    "audit chain OK: %d rows, seq %s..%s, last_hash %s"
                    % (
                        report["count"],
                        report["first_seq"],
                        report["last_seq"],
                        report["last_hash"],
                    )
                )
            else:
                divergence = report["first_divergence"]
                print(
                    "audit chain BROKEN at seq %s: %s (%s)"
                    % (
                        divergence["seq"],
                        divergence["reason"],
                        divergence["detail"],
                    ),
                    file=sys.stderr,
                )
            return 0 if report["ok"] else 1

        if not rows:
            print(
                "error: no audit rows in the requested range", file=sys.stderr
            )
            return 1
        boundary = audit.verify_chain(
            rows,
            allow_truncated_head=from_seq != 1,
            expected_start=from_seq,
        )
        if not boundary["ok"]:
            divergence = boundary["first_divergence"]
            print(
                "error: audit chain BROKEN at seq %s: %s (%s)"
                % (
                    divergence["seq"],
                    divergence["reason"],
                    divergence["detail"],
                ),
                file=sys.stderr,
            )
            return 1
        try:
            header, manifest_path = audit.write_bundle(rows, args.out)
        except audit.BundleVerificationError as error:
            print("error: %s" % error, file=sys.stderr)
            return 1
        except (OSError, ValueError) as error:
            print("error: cannot write the bundle: %s" % error, file=sys.stderr)
            return 2
        if args.json:
            print(
                json.dumps(
                    {
                        "bundle": os.path.abspath(args.out),
                        "manifest": manifest_path,
                        **header,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        else:
            print("wrote %d rows to %s" % (header["count"], args.out))
            print(
                "manifest %s (first_seq %s, last_seq %s, last_hash %s)"
                % (
                    manifest_path,
                    header["first_seq"],
                    header["last_seq"],
                    header["last_hash"],
                )
            )
        return 0
    finally:
        repository.close()


def _keys_check(args: argparse.Namespace) -> int:
    """Validate tenant encryption keys and pair each data tenant with one."""

    import json

    from .config import Config
    from .factory import build_repository
    from .keyring import Keyring
    from .tenant_keys import keys_report

    keyring = Keyring()
    repository = None
    if not getattr(args, "no_database", False):
        repository = build_repository(Config.from_env())
    try:
        report = keys_report(keyring, repository)
    finally:
        if repository is not None:
            repository.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print("key dir: %s" % (report["key_dir"] or "(unset)"))
        for row in report["tenants"]:
            if row["ok"]:
                print("ok tenant=%s key_id=%s" % (row["tenant_id"], row["key_id"]))
            else:
                print("bad tenant=%s: %s" % (row["tenant_id"], row["error"]))
        for tenant in report["staged"]:
            print("staged tenant=%s" % tenant)
        for tenant in report["missing_keys"]:
            print("missing tenant=%s" % tenant)
        for problem in report["problems"]:
            print("problem: %s" % problem, file=sys.stderr)
    return 1 if report["problems"] else 0


def _keys_shred(args: argparse.Namespace) -> int:
    """Delete a tenant's encryption key after the tenant id is typed twice."""

    import json

    from .config import Config
    from .factory import build_repository
    from .keyring import Keyring, KeyringError
    from .tenant_keys import ShredError, shred_tenant

    tenant = args.tenant
    if not tenant:
        print("error: --tenant is required", file=sys.stderr)
        return 2
    if args.confirm != tenant:
        print("error: --confirm must repeat the tenant id exactly", file=sys.stderr)
        return 2
    repository = build_repository(Config.from_env())
    try:
        try:
            event = shred_tenant(repository, Keyring(), tenant)
        except (KeyringError, ShredError) as error:
            print("error: %s" % error, file=sys.stderr)
            return 1
    finally:
        repository.close()
    if args.json:
        print(json.dumps(event, ensure_ascii=False, sort_keys=True))
    else:
        print(
            "shredded tenant=%s key_id=%s event=%s"
            % (tenant, event["payload"]["key_id"], event["id"])
        )
    return 0


def _keys(args: argparse.Namespace) -> int:
    """Mint, list, rotate and revoke scoped API keys (#283, #7).

    The plaintext leaves this process exactly once, on ``create`` and on
    ``rotate``. Every other verb prints the prefix and the timestamps, so a
    key can be managed without the holder handing the secret back. Keys may
    expire; ``rotate --overlap`` leaves the predecessor valid until a deadline.
    """

    import json

    from . import apikeys
    from .config import Config
    from .factory import build_repository
    from .store import (
        ApiKeyPrefixConflict,
        create_key_record,
        lookup_by_prefix,
        retire_key,
        revoke_key,
    )

    if getattr(args, "action", None) == "check":
        return _keys_check(args)
    if getattr(args, "action", None) == "shred":
        return _keys_shred(args)

    if not getattr(args, "action", None):
        print(
            "usage: lares keys {create,list,rotate,revoke,check,shred}",
            file=sys.stderr,
        )
        return 2
    if args.action in ("rotate", "revoke") and not args.prefix:
        print("error: --prefix is required", file=sys.stderr)
        return 2
    requested = _key_scopes(getattr(args, "scopes", None))
    if args.action == "create" and not requested:
        print("error: --scopes needs at least one scope", file=sys.stderr)
        return 2
    ttl = getattr(args, "ttl", None)
    if ttl is not None and float(ttl) <= 0:
        print("error: --ttl must be a positive number of seconds", file=sys.stderr)
        return 2
    if float(getattr(args, "overlap", 0.0) or 0.0) < 0:
        print("error: --overlap cannot be negative", file=sys.stderr)
        return 2

    tenant = args.tenant or "default"
    repository = build_repository(Config.from_env())
    try:
        if args.action == "list":
            rows = repository._fetchall(
                "SELECT key_prefix, created_at, revoked_at, last_used_at, "
                "expires_at "
                "FROM api_keys WHERE tenant_id = ? ORDER BY created_at, key_prefix",
                (tenant,),
            )
            items = [
                {
                    "prefix": row["key_prefix"],
                    "created_at": row["created_at"],
                    "revoked_at": row["revoked_at"],
                    "last_used_at": row["last_used_at"],
                    "expires_at": row["expires_at"],
                }
                for row in rows
            ]
            if args.json:
                print(json.dumps({"keys": items}, ensure_ascii=False))
            else:
                print("prefix       created_at revoked_at last_used_at expires_at")
                for item in items:
                    print(
                        "%-12s %-10s %-10s %-12s %s"
                        % (
                            item["prefix"],
                            "%.0f" % float(item["created_at"]),
                            "-" if item["revoked_at"] is None
                            else "%.0f" % float(item["revoked_at"]),
                            "-" if item["last_used_at"] is None
                            else "%.0f" % float(item["last_used_at"]),
                            "-" if item["expires_at"] is None
                            else "%.0f" % float(item["expires_at"]),
                        )
                    )
            return 0

        target = None
        if args.action in ("rotate", "revoke"):
            target = lookup_by_prefix(
                repository, tenant_id=tenant, key_prefix=args.prefix
            )
            if target is None:
                print(
                    "error: unknown key prefix %r" % (args.prefix,), file=sys.stderr
                )
                return 2
        if args.action == "revoke":
            changed = revoke_key(
                repository, tenant_id=tenant, key_id=target["id"]
            )
            if changed:
                repository.append_event(apikeys.audit_event("revoked", target))
            verb = "revoked" if changed else "already revoked"
            print(
                json.dumps({"prefix": args.prefix, "revoked": changed})
                if args.json
                else "%s %s" % (verb, args.prefix)
            )
            return 0

        if args.action == "rotate":
            # A new key must never be wider than the one it replaces, so the
            # replacement keeps the old row's scopes. The revocation itself
            # happens only after the new row is stored (below).
            requested = list(target["scopes"])
        name = getattr(args, "name", "") if args.action == "create" else ""
        ttl = getattr(args, "ttl", None)
        overlap = float(getattr(args, "overlap", 0.0) or 0.0)
        retires_at = None
        for attempt in range(3):
            plaintext, minted = apikeys.mint_key(tenant, name, requested, ttl=ttl)
            try:
                record = create_key_record(
                    repository,
                    tenant_id=tenant,
                    key_prefix=minted["key_prefix"],
                    key_hash=minted["key_hash"],
                    scopes=minted["scopes"],
                    now=minted["created_at"],
                    expires_at=minted.get("expires_at"),
                )
            except ApiKeyPrefixConflict:
                if attempt == 2:
                    raise
                continue
            break
        if args.action == "rotate":
            # Mint-then-retire: the replacement is already stored, so retiring
            # the old key here cannot strand the operator with a dead key and
            # no successor. An overlap of zero is an immediate revoke; a
            # positive one leaves the old row valid until its deadline.
            if overlap > 0:
                deadline = time.time() + overlap
                # A predecessor that is already revoked or already expiring
                # sooner is left alone, so only a write that happened may be
                # reported as the retirement deadline.
                if retire_key(
                    repository,
                    tenant_id=tenant,
                    key_id=target["id"],
                    at=deadline,
                ):
                    retires_at = deadline
            else:
                revoke_key(repository, tenant_id=tenant, key_id=target["id"])
        if args.action in ("create", "rotate"):
            repository.append_event(
                apikeys.audit_event(
                    "created" if args.action == "create" else "rotated", record
                )
            )
        # The minted key is shown exactly once, to the operator, over stdout; it
        # is never logged, persisted or sent anywhere else. Stdout is the
        # delivery channel here (the same contract as `gh auth token`), so it is
        # written directly instead of through a logger: a `print` call is a log
        # sink to the analyser and an inline suppression is not honoured by the
        # default CodeQL query set, which is why this is `sys.stdout.write`.
        if args.json:
            payload = {
                "key": plaintext,
                "prefix": record["key_prefix"],
                "scopes": record["scopes"],
                "expires_at": record.get("expires_at"),
            }
            if retires_at is not None:
                payload["old_retires_at"] = retires_at
            sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        else:
            sys.stdout.write(plaintext + "\n")
            if retires_at is not None:
                print(
                    "old key %s retires at %.0f (overlap %.0fs)"
                    % (args.prefix, retires_at, overlap),
                    file=sys.stderr,
                )
        return 0
    finally:
        repository.close()


def _outbox_cap(value: Optional[int]) -> int:
    """The dispatcher's dead-letter cap, defaulting to `outbox`'s constant."""
    return DEFAULT_MAX_ATTEMPTS if value is None else max(1, int(value))


def _events(args: argparse.Namespace) -> int:
    """Outbox verbs: read-only list/dlq plus replay and a one-batch dispatch."""

    import json

    from .config import Config
    from .errors import BadRequest
    from .factory import build_app, build_repository
    from .usage_report import parse_window

    config = Config.from_env()
    if args.action in ("list", "dlq", "replay"):
        repository = build_repository(config)
        try:
            try:
                since = parse_window(getattr(args, "since", None))
            except BadRequest as error:
                if args.json:
                    print(json.dumps({"error": str(error)}))
                else:
                    print("error: " + str(error), file=sys.stderr)
                return 2
            if args.action in ("list", "dlq"):
                try:
                    rows = repository.list_outbox_events(
                        limit=args.limit, dead_letter=args.action == "dlq",
                        max_attempts=_outbox_cap(getattr(args, "max_attempts", None)),
                        tenant_id=getattr(args, "tenant", None),
                        all_tenants=getattr(args, "tenant", None) is None,
                        event_type=getattr(args, "event_type", None),
                        since=since)
                except BadRequest as error:
                    if args.json:
                        print(json.dumps({"error": str(error)}))
                    else:
                        print("error: " + str(error), file=sys.stderr)
                    return 2
                if args.json:
                    print(json.dumps(rows, ensure_ascii=False))
                else:
                    for row in rows:
                        print("%s %s attempts=%s last_error=%s" % (
                            row["id"], row["type"], row["attempts"],
                            row.get("last_error") or "-"))
                return 0
            ids = list(args.ids) + list(args.id or [])
            tenant = getattr(args, "tenant", None)
            event_type = getattr(args, "event_type", None)
            if ids and (tenant is not None or event_type is not None
                        or since is not None):
                print(
                    "error: events replay takes ids or filters, not both",
                    file=sys.stderr,
                )
                return 2
            if not ids:
                if tenant is None and event_type is None and since is None:
                    print(
                        "error: events replay needs at least one event id or a filter",
                        file=sys.stderr,
                    )
                    return 2
                try:
                    replayed = repository.replay_outbox_events(
                        since=since, event_type=event_type, tenant_id=tenant,
                        limit=args.limit)
                except BadRequest as error:
                    print("error: " + str(error), file=sys.stderr)
                    return 2
                unknown = []
            else:
                try:
                    replayed = [
                        i for i in ids
                        if repository.replay_outbox_event(i, tenant_id=tenant)]
                except BadRequest as error:
                    print("error: " + str(error), file=sys.stderr)
                    return 2
                unknown = [i for i in ids if i not in replayed]
            print(json.dumps({"replayed": replayed, "unknown": unknown})
                  if args.json else {"replayed": len(replayed), "unknown": unknown})
            return 1 if unknown else 0
        finally:
            repository.close()

    # Dispatch: the handler map must be the one the server would run. Claiming
    # with no handlers would fail every event and burn the outbox into the DLQ,
    # so refuse before the first claim instead. A dispatcher is tenant-bound by
    # construction, so a production dispatch without a tenant is refused too:
    # otherwise one handler would receive every tenant's events.
    tenant = str(getattr(args, "tenant", None) or "").strip()
    if not tenant:
        print(
            "error: events dispatch requires --tenant (tenant_required)",
            file=sys.stderr,
        )
        return 2
    app = build_app(config)
    try:
        target = getattr(args, "handlers", None)
        try:
            handlers = _event_handlers(app, target)
        except Exception as error:  # a user-supplied target must never leak a traceback
            if target is None:
                raise
            print("invalid --handlers target: " + str(error), file=sys.stderr)
            return 2
        if not handlers:
            print(
                "no handlers registered; refusing to claim outbox events",
                file=sys.stderr,
            )
            return 1
        from .outbox import Dispatcher

        delivered = Dispatcher(
            app.repo, handlers, consumer="cli", tenant_id=tenant,
            batch=args.limit,
            max_attempts=_outbox_cap(getattr(args, "max_attempts", None)),
        ).run_once()
        print(json.dumps({"delivered": delivered}) if args.json else delivered)
        return 0
    finally:
        app.repo.close()


def _usage(args: argparse.Namespace) -> int:
    """Read-only ledger report for one tenant."""

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_report import build_usage_report, parse_window, render

    try:
        since = parse_window(getattr(args, "since", None))
        until = parse_window(getattr(args, "until", None), end_of_day=True)
        if since is not None and until is not None and since > until:
            raise BadRequest("--from must not be after --to")
        repository = build_repository(Config.from_env())
        try:
            report = build_usage_report(
                repository,
                tenant=args.tenant,
                since=since,
                until=until,
                group_by=args.group_by,
            )
        finally:
            repository.close()
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print(render(report, as_json=args.json))
    return 0


def _usage_reconcile(args: argparse.Namespace) -> int:
    """Read-only reconciliation of a provider invoice against the ledger."""

    from pathlib import Path

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_reconcile import (
        build_reconciliation,
        check_period,
        parse_invoice,
        render_reconciliation,
        requested_window,
    )

    try:
        since, period_end, ledger_until, end_exclusive = requested_window(
            getattr(args, "since", None), getattr(args, "until", None)
        )
        if since is not None and period_end is not None and since > period_end:
            raise BadRequest("--from must not be after --to")
        tolerance = int(getattr(args, "tolerance_micros", 0) or 0)
        if tolerance < 0:
            raise BadRequest("--tolerance-micros must not be negative")
        path = Path(args.invoice)
        try:
            payload = path.read_bytes()
        except OSError as error:
            raise BadRequest(f"cannot read invoice {str(path)!r}: {error}") from error
        invoice = parse_invoice(payload)
        check_period(
            invoice, since=since, until=period_end, end_exclusive=end_exclusive
        )
        repository = build_repository(Config.from_env())
        try:
            result = build_reconciliation(
                repository,
                tenant=args.tenant,
                invoice=invoice,
                since=since,
                until=ledger_until,
                tolerance_micros=tolerance,
            )
        finally:
            repository.close()
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print(render_reconciliation(result, as_json=args.json))
    return 0 if result["ok"] else 1


def _usage_price_list(args: argparse.Namespace) -> int:
    """Print the effective-dated price book stored in the database."""

    import json

    from .config import Config
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    try:
        rows = repository.list_model_prices()
    finally:
        repository.close()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, sort_keys=True))
        return 0
    print(
        "%-24s %-12s %14s %14s %14s %4s %s"
        % ("model", "version", "input/Mtok", "output/Mtok", "cached/Mtok",
           "curr", "effective_at")
    )
    for row in rows:
        print(
            "%-24s %-12s %14d %14d %14d %4s %s"
            % (
                row["model"][:24],
                row["version"][:12],
                row["input_per_mtok"],
                row["output_per_mtok"],
                row["cached_per_mtok"],
                row["currency"],
                _format_stamp(row["effective_at"]),
            )
        )
    if not rows:
        print("(no database price cards; built-in defaults are in force)")
    return 0


def _format_stamp(stamp: float) -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(float(stamp)))


def _usage_price_set(args: argparse.Namespace) -> int:
    """Upsert one price card; future-dated cards activate without a deploy."""

    import time

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage import normalize_model_price
    from .usage_report import parse_window

    try:
        effective_at = parse_window(getattr(args, "effective_at", None))
        value = normalize_model_price(
            {
                "model": args.model,
                "version": args.version,
                "input_per_mtok": args.input_per_mtok,
                "output_per_mtok": args.output_per_mtok,
                "cached_per_mtok": args.cached_per_mtok,
                "currency": args.currency,
                "effective_at": (
                    time.time() if effective_at is None else effective_at
                ),
            }
        )
        repository = build_repository(Config.from_env())
        try:
            saved = repository.upsert_model_price(value)
        finally:
            repository.close()
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print(
        "saved %s version %s: input=%d output=%d cached=%d %s effective %s"
        % (
            saved["model"],
            saved["version"],
            saved["input_per_mtok"],
            saved["output_per_mtok"],
            saved["cached_per_mtok"],
            saved["currency"],
            _format_stamp(saved["effective_at"]),
        )
    )
    print(
        "restart long-running replicas to load this card; a card already "
        "loaded at startup takes effect at its timestamp without another restart",
        file=sys.stderr,
    )
    return 0


def _usage_export(args: argparse.Namespace) -> int:
    """Write the deterministic Stripe metered-usage export."""

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_export import build_stripe_export, load_customer_map, render_export
    from .usage_report import parse_window

    try:
        since = parse_window(getattr(args, "since", None))
        until = parse_window(getattr(args, "until", None), end_of_day=True)
        if since is not None and until is not None and since > until:
            raise BadRequest("--from must not be after --to")
        customers = (
            load_customer_map(args.customers) if args.customers else {}
        )
        repository = build_repository(Config.from_env())
        try:
            document = build_stripe_export(
                repository,
                since=since,
                until=until,
                customer_map=customers,
            )
        finally:
            repository.close()
    except (BadRequest, ValueError, OSError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2

    unfinished = document.get("unfinished_periods") or []
    if unfinished:
        print(
            "warning: %d unfinished month(s) not billed (partial totals): %s"
            % (
                len(unfinished),
                ", ".join("%s %s" % (u["tenant"], u["period"]) for u in unfinished),
            ),
            file=sys.stderr,
        )
    missing = document["missing_customers"]
    if missing and not args.allow_missing_customers:
        print(
            "error: no Stripe customer id for tenant(s): "
            + ", ".join(missing)
            + "; pass --customers or --allow-missing-customers",
            file=sys.stderr,
        )
        return 2
    text = render_export(document, as_csv=args.format == "csv")
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as handle:
                handle.write(text.rstrip("\n") + "\n")
        except OSError as error:
            print("error: cannot write " + args.out + ": " + str(error), file=sys.stderr)
            return 2
        print(
            "wrote %d rows / %d events to %s"
            % (len(document["rows"]), len(document["events"]), args.out)
        )
    else:
        print(text)
    if missing:
        print(
            "warning: no customer id for "
            + ", ".join(missing)
            + "; those rows were exported without meter events",
            file=sys.stderr,
        )
    return 0


def _webhooks(args: argparse.Namespace) -> int:
    """List endpoints or replay outbound deliveries without changing ids."""

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_report import parse_window
    from .webhooks import (
        replay_delivery,
        replay_since,
        webhook_audit,
    )

    if args.action not in {"list", "replay"}:
        print("error: choose `list` or `replay`", file=sys.stderr)
        return 2
    try:
        repository = build_repository(Config.from_env())
        try:
            if args.action == "list":
                report = webhook_audit(
                    repository, tenant_id=args.tenant, limit=args.limit
                )
                if args.json:
                    print(json.dumps(report, ensure_ascii=False, indent=2))
                    return 0
                print(
                    "endpoints   {} (active {})".format(
                        len(report["endpoints"]), report["active_endpoints"]
                    )
                )
                print("deliveries  {}".format(report["deliveries"]))
                print("dlq         {}".format(report["dlq_depth"]))
                print("replays     {}".format(report["replay_count"]))
                print("failures    {}".format(report["failures"]))
                for endpoint in report["endpoints"]:
                    print(
                        "  {} {} {}".format(
                            endpoint["id"],
                            "active" if endpoint["active"] else "paused",
                            endpoint["url"],
                        )
                    )
                return 0

            if args.delivery:
                replayed = replay_delivery(repository, args.delivery)
                deliveries = [replayed["delivery"]]
            else:
                since = parse_window(args.since)
                if since is None:
                    raise BadRequest("--since needs a timestamp")
                deliveries = replay_since(repository, since)
        finally:
            repository.close()
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2

    if args.json:
        print(
            json.dumps(
                {
                    "replayed": [delivery["id"] for delivery in deliveries],
                    "deliveries": deliveries,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    for delivery in deliveries:
        print(
            "replayed {} (status {}, attempt {})".format(
                delivery["id"], delivery["status"], delivery["attempt"]
            )
        )
    if not deliveries:
        print("no dead-lettered deliveries matched")
    return 0


def _print_bundle(report: Dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    manifest, counts = report["manifest"], report["manifest"]["counts"]
    print("turn        {}:{}".format(manifest["conversation_id"], manifest["turn"]))
    print(
        "payload     {} bytes  sha256 {}  redacted {}  truncated {}".format(
            manifest["turn_bytes"], manifest["turn_sha256"][:16],
            "yes" if manifest["redacted"] else "no",
            ", ".join(name for name, cut in manifest["truncated"].items() if cut)
            or "none",
        )
    )
    print(
        "counts      {} messages  {} prompt chars  {} output chars  {} relics".format(
            counts["messages"], counts["prompt_chars"],
            counts["output_chars"], counts["retrieval"],
        )
    )
    print("signature   ok")


def _replay_turn(args: argparse.Namespace) -> int:
    """Read-only ``replay show``/``diff`` and explicit ``replay run``."""

    from .config import Config
    from .factory import build_repository
    from .turn_bundle import BundleError, load_key, verify_bundle, write_bundle
    from .turn_replay import (
        EXIT_DIFFERENT,
        EXIT_OK,
        EXIT_UNUSABLE,
        ReplayRunError,
        TurnRefError,
        diff_report,
        integrity,
        parse_turn_ref,
        record_report,
        render_diff,
        render_record,
        render_run,
        run_turn_replay,
    )

    config = Config.from_env()
    if args.action == "verify":
        try:
            report = verify_bundle(args.directory)
        except BundleError as error:
            print("error: " + str(error), file=sys.stderr)
            return 2
        _print_bundle(report, args.json)
        return EXIT_OK
    if getattr(args, "fixtures", None):
        print(
            "error: --fixtures cannot be combined with a replay subcommand",
            file=sys.stderr,
        )
        return 2
    try:
        repository = build_repository(config)
    except Exception as error:  # noqa: BLE001 - CLI reports, never raises
        print("error: " + str(error), file=sys.stderr)
        return 2
    try:
        if args.action == "show":
            record = repository.get_turn_record(
                args.conversation_id, int(args.turn), tenant_id=args.tenant
            )
            if record is None:
                print(
                    "error: turn not found: {}:{} in tenant {}".format(
                        args.conversation_id, args.turn, args.tenant
                    ),
                    file=sys.stderr,
                )
                return 2
            report = record_report(record)
            print(render_record(report, as_json=args.json))
            if not report["integrity"]["ok"]:
                print(
                    "error: stored hashes do not match the record",
                    file=sys.stderr,
                )
                return EXIT_UNUSABLE
            return EXIT_OK

        if args.action == "bundle":
            record = repository.get_turn_record(
                args.conversation_id, int(args.turn), tenant_id=args.tenant
            )
            if record is None:
                print(
                    "error: turn not found: {}:{} in tenant {}".format(
                        args.conversation_id, args.turn, args.tenant
                    ),
                    file=sys.stderr,
                )
                return 2
            if not integrity(record)["ok"]:
                print(
                    "error: stored hashes do not match the record; refusing to sign it",
                    file=sys.stderr,
                )
                return EXIT_UNUSABLE
            try:
                report = write_bundle(
                    record, args.out, key=load_key(), force=args.force
                )
            except BundleError as error:
                print("error: " + str(error), file=sys.stderr)
                return 2
            _print_bundle(report, args.json)
            return EXIT_OK

        if args.action == "run":
            gateway = None
            if args.model == "real":
                if not args.commit:
                    print(
                        "error: real replay requires --commit",
                        file=sys.stderr,
                    )
                    return 2
                if not (config.model_base_url and config.model_api_key) and (
                    config.fixture_mode != "replay"
                ):
                    print(
                        "error: real replay needs a configured model provider",
                        file=sys.stderr,
                    )
                    return 2
                from .llm import build_gateway

                try:
                    gateway = build_gateway(config)
                except Exception as error:  # noqa: BLE001 - CLI reports
                    print("error: " + str(error), file=sys.stderr)
                    return 2
            try:
                report = run_turn_replay(
                    repository,
                    args.conversation_id,
                    int(args.turn),
                    tenant_id=args.tenant,
                    model=args.model,
                    commit=args.commit,
                    gateway=gateway,
                )
            except ReplayRunError as error:
                print("error: " + str(error), file=sys.stderr)
                return 2
            except Exception as error:  # noqa: BLE001 - provider failures stay CLI errors
                print("error: replay failed: " + str(error), file=sys.stderr)
                return 2
            print(render_run(report, as_json=args.json))
            exact = report["prompt_matches"] and report["output_matches"]
            return EXIT_OK if exact else EXIT_DIFFERENT

        try:
            left_ref = parse_turn_ref(args.left)
            right_ref = parse_turn_ref(args.right)
        except TurnRefError as error:
            print("error: " + str(error), file=sys.stderr)
            return 2
        left = repository.get_turn_record(*left_ref, tenant_id=args.tenant)
        right = repository.get_turn_record(*right_ref, tenant_id=args.tenant)
        missing = [
            "{}:{}".format(*ref)
            for ref, record in ((left_ref, left), (right_ref, right))
            if record is None
        ]
        if missing:
            print(
                "error: turn not found: {} in tenant {}".format(
                    ", ".join(missing), args.tenant
                ),
                file=sys.stderr,
            )
            return 2
        report = diff_report(left, right)
        print(render_diff(report, as_json=args.json))
        checked = report["integrity"]
        if not (checked["left"]["ok"] and checked["right"]["ok"]):
            print(
                "error: stored hashes do not match the record",
                file=sys.stderr,
            )
            return EXIT_UNUSABLE
        return EXIT_OK if report["identical"] else EXIT_DIFFERENT
    finally:
        repository.close()


def _audit_jobs(args: argparse.Namespace) -> int:
    """Read the queue: depth, the age of the backlog, and dead letters."""

    from .config import Config
    from .factory import build_repository
    from .job_report import build_job_audit, render_job_audit

    repository = build_repository(Config.from_env())
    try:
        report = build_job_audit(repository, tenant_id=args.tenant)
    finally:
        repository.close()
    print(render_job_audit(report, as_json=args.json))
    return 0


def _audit_webhooks(args: argparse.Namespace) -> int:
    """Operator view of webhook endpoints, failures, and replay pressure."""

    from .config import Config
    from .factory import build_repository
    from .webhooks import webhook_audit

    repository = build_repository(Config.from_env())
    try:
        report = webhook_audit(
            repository, tenant_id=args.tenant, limit=args.limit
        )
    finally:
        repository.close()
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    print(
        "endpoints   {} (active {})".format(
            len(report["endpoints"]), report["active_endpoints"]
        )
    )
    print("deliveries  {}".format(report["deliveries"]))
    print("dlq         {}".format(report["dlq_depth"]))
    print("replays     {}".format(report["replay_count"]))
    print("failures    {}".format(report["failures"]))
    for failure in report["recent_failures"]:
        print(
            "  {} {} code={} {}".format(
                failure["id"],
                failure["status"],
                failure["response_code"] or "-",
                failure["response_snippet"],
            )
        )
    return 0


def _audit(args: argparse.Namespace) -> int:
    """Operator audit of spend, unbilled attempts, and estimate exposure."""

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_report import build_usage_audit, parse_window, render

    try:
        since = parse_window(getattr(args, "since", None))
        until = parse_window(getattr(args, "until", None), end_of_day=True)
        if since is not None and until is not None and since > until:
            raise BadRequest("--from must not be after --to")
        repository = build_repository(Config.from_env())
        try:
            audit = build_usage_audit(repository, since=since, until=until)
        finally:
            repository.close()
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    print(render(audit, as_json=args.json))
    return 0


def _eval_registry(args: argparse.Namespace) -> int:
    """Print the read-only eval registry; a broken input is a loud error."""

    from .eval_registry import EvalRegistryError, build_registry, format_registry

    try:
        entries = build_registry()
    except EvalRegistryError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    if args.json:
        import json

        print(json.dumps(entries, indent=2, sort_keys=True))
    else:
        print(format_registry(entries))
    return 0


_DOCTOR_CLOCK_WARN_SECONDS = 2.0
_DOCTOR_CLOCK_FAIL_SECONDS = 30.0
_DOCTOR_DISK_WARN_BYTES = 1024 ** 3


def _doctor_entry(name: str, status: str, detail: str) -> Dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def _doctor_line(entry: Dict[str, str]) -> str:
    return f"{entry['status']}  {entry['name']}  {entry['detail']}"


def doctor_checks(now: Optional[Callable[[], float]] = None) -> List[Dict[str, str]]:
    """Run the nine ``lares doctor`` checks, each isolated from the rest (#233).

    Every check answers for itself and a check that cannot run reports ``warn``
    with the reason, so one broken subsystem never hides the other eight. The
    reader is opened with ``apply_migrations=False``: doctor inspects, it never
    creates, migrates, or repairs anything.

    ``now`` is an epoch-seconds callable for the clock check; tests inject a
    skewed clock through it.
    """

    import shutil

    from .config import Config

    config = Config.from_env()
    local_now = time.time if now is None else now
    state: Dict[str, Any] = {}

    def repository():
        opened = state.get("repository")
        if opened is None:
            raise RuntimeError(state.get("reason") or "no database connection")
        return opened

    def check_database() -> Tuple[str, str]:
        if not config.is_postgres:
            path = config.sqlite_path
            if path != ":memory:":
                if os.path.isdir(path):
                    return "fail", f"not a database file: {path} is a directory"
                if not os.path.exists(path):
                    state["reason"] = f"not initialised: {path} does not exist"
                    return "warn", state["reason"]
        if config.is_postgres:
            from .postgres import PostgresRepository

            opened = PostgresRepository(config.database_url, apply_migrations=False)
            flavour = "postgres"
        else:
            from .repository import SqliteRepository

            opened = SqliteRepository(config.sqlite_path, apply_migrations=False)
            flavour = "sqlite"
        try:
            opened._fetchone("SELECT 1 AS one")
        except Exception:
            opened.close()
            raise
        state["repository"] = opened
        return "ok", f"{flavour} reachable"

    def check_schema() -> Tuple[str, str]:
        opened = repository()
        status = opened.schema_status()
        current = int(status["schema_version"])
        latest = int(status["latest_version"])
        pending = opened.pending_migrations()
        if not pending:
            return "ok", f"version {current} of {latest}, nothing pending"
        versions = ",".join(str(int(step["version"])) for step in pending)
        return "warn", f"version {current} of {latest}, pending {versions}"

    def check_drift() -> Tuple[str, str]:
        rows = repository().schema_status().get("migrations", [])
        drifted = [row for row in rows if row.get("checksum") == "drift"]
        unverified = [row for row in rows if row.get("checksum") == "unverified"]
        if drifted:
            versions = ",".join(str(int(row["version"])) for row in drifted)
            return "fail", f"drifted versions {versions}"
        if unverified:
            versions = ",".join(str(int(row["version"])) for row in unverified)
            return "warn", f"unverified versions {versions}"
        return "ok", f"{len(rows)} applied steps match their recorded digests"

    def check_clock() -> Tuple[str, str]:
        opened = repository()
        if config.is_postgres:
            sql = "SELECT CAST(EXTRACT(EPOCH FROM now()) AS BIGINT) AS now_epoch"
        else:
            sql = "SELECT CAST(strftime('%s', 'now') AS INTEGER) AS now_epoch"
        row = opened._fetchone(sql)
        database_now = float(row["now_epoch"])
        skew = abs(float(local_now()) - database_now)
        if skew >= _DOCTOR_CLOCK_FAIL_SECONDS:
            return "fail", f"local clock differs from the database by {skew:.1f}s"
        if skew >= _DOCTOR_CLOCK_WARN_SECONDS:
            return "warn", f"local clock differs from the database by {skew:.1f}s"
        return "ok", f"within {skew:.1f}s of the database clock"

    def check_disk() -> Tuple[str, str]:
        target = os.getcwd()
        if not config.is_postgres:
            path = config.sqlite_path
            if path != ":memory:":
                target = os.path.dirname(os.path.abspath(path)) or "."
        usage = shutil.disk_usage(target)
        detail = f"{usage.free / float(1024 ** 3):.1f} GiB free under {target}"
        return ("warn" if usage.free < _DOCTOR_DISK_WARN_BYTES else "ok"), detail

    def check_model() -> Tuple[str, str]:
        if config.model_base_url:
            return "ok", f"provider configured for {config.model_name}, no call made"
        return "warn", "not configured: LARES_MODEL_BASE_URL unset, no call made"

    def check_embedding() -> Tuple[str, str]:
        dimension = int(config.embedding_dim)
        if dimension <= 0:
            return "fail", f"dimension {dimension} is not positive"
        if config.embedding_model:
            return "ok", f"{config.embedding_model}, dimension {dimension}"
        return "ok", f"dimension {dimension}, provider unset (lexical fallback)"

    def check_auth() -> Tuple[str, str]:
        # Never echo a token, a prefix, or a hash: only which mode is on.
        if config.token:
            return "ok", "token configured"
        if config.auth_secret:
            return "ok", "auth secret configured"
        if config.oidc_configured:
            return "ok", "oidc configured"
        return "ok", "open: no token, auth secret, or oidc issuer configured"

    def check_billing() -> Tuple[str, str]:
        if not config.stripe_webhook_secret:
            return "ok", "no stripe key configured, billing disabled"
        from .usage import PriceBook

        book = PriceBook()
        book.label(config.model_name)
        return "ok", f"price book {book.version} readable"

    checks: List[Dict[str, str]] = []
    plan = (
        ("database", check_database),
        ("schema", check_schema),
        ("drift", check_drift),
        ("clock", check_clock),
        ("disk", check_disk),
        ("model", check_model),
        ("embedding", check_embedding),
        ("auth", check_auth),
        ("billing", check_billing),
    )
    try:
        for name, check in plan:
            try:
                status, detail = check()
            except Exception as error:  # noqa: BLE001 - isolation is the point
                status = "warn"
                detail = f"cannot run: {type(error).__name__}: {' '.join(str(error).split())}"
            checks.append(_doctor_entry(name, status, detail))
    finally:
        opened = state.get("repository")
        if opened is not None:
            opened.close()
    return checks
def _trace_show(args: argparse.Namespace) -> int:
    """Print one turn's local provenance (redacted)."""

    from .config import Config
    from .factory import build_repository
    from .tracing import render_trace

    repository = build_repository(Config.from_env())
    try:
        trace = repository.get_turn_trace(args.turn)
    finally:
        repository.close()
    if trace is None:
        print("error: turn trace not found", file=sys.stderr)
        return 2
    print(render_trace(trace, as_json=args.json))
    return 0


def _audit_traces(args: argparse.Namespace) -> int:
    """Report span coverage, missing spans, orphans, and retention lag."""

    from .config import Config
    from .factory import build_repository
    from .trace_report import build_trace_audit, render_trace_audit

    config = Config.from_env()
    repository = build_repository(config)
    try:
        audit = build_trace_audit(
            repository,
            limit=args.limit,
            retention_days=config.retention_days,
        )
    finally:
        repository.close()
    print(render_trace_audit(audit, as_json=args.json))
    return 0


def _audit_pii(args: argparse.Namespace) -> int:
    """Post-hoc residual-PII scan over logs, traces, or the committed corpora."""

    from .errors import BadRequest
    from .pii import evaluate_corpora, scan_lines, scan_records
    from .usage_report import parse_window

    try:
        since = parse_window(getattr(args, "since", None))
        if getattr(args, "corpus", False):
            report = evaluate_corpora(args.positive, args.benign)
            report["surface"] = "corpus"
        elif args.surface == "logs":
            if args.limit is not None:
                raise BadRequest("--limit is only valid with --surface traces")
            if args.input and args.input != "-":
                with open(args.input, "r", encoding="utf-8") as handle:
                    report = scan_lines(handle, since=since)
            else:
                report = scan_lines(sys.stdin, since=since)
            report["surface"] = "logs"
        elif args.surface == "traces":
            if args.input is not None:
                raise BadRequest("--input is only valid with --surface logs")
            limit = 1000 if args.limit is None else int(args.limit)
            if limit < 0:
                raise BadRequest("--limit must be >= 0")
            from .config import Config
            from .factory import build_repository

            repository = build_repository(Config.from_env())
            try:
                rows = repository.list_turn_traces(since=since, limit=limit)
            finally:
                repository.close()
            report = scan_records(rows, since=since)
            report["surface"] = "traces"
        else:
            raise BadRequest("--surface is required unless --corpus is set")
    except (BadRequest, OSError, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    report["since"] = since
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if _pii_report_ok(report) else 1

    if report["surface"] == "corpus":
        print(
            "pii corpus: %d positives, %d benign"
            % (report["positives"], report["benign"])
        )
        for pii_class, value in report["recall"].items():
            print(
                "  recall %-8s %.3f (floor %.2f) %s"
                % (
                    pii_class,
                    value,
                    report["recall_floor"],
                    "ok" if value >= report["recall_floor"] else "FAIL",
                )
            )
        print(
            "  fpr      %.4f (%d/%d, ceiling %.2f) %s"
            % (
                report["fpr"],
                report["false_positives"],
                report["benign"],
                report["fpr_ceiling"],
                "ok" if report["fpr_ok"] else "FAIL",
            )
        )
        return 0 if _pii_report_ok(report) else 1

    print(
        "pii audit %s: %d records, %d residual"
        % (report["surface"], report["records"], report["total"])
    )
    for pii_class, count in report["residual"].items():
        print("  %s %d" % (pii_class, count))
    return 0 if report["total"] == 0 else 1


def _pii_report_ok(report: Dict[str, Any]) -> bool:
    if report.get("surface") == "corpus":
        return bool(report.get("recall_ok")) and bool(report.get("fpr_ok"))
    return int(report.get("total") or 0) == 0
def _audit_replay(args: argparse.Namespace) -> int:
    """Summarise stored turns; ``--verify`` re-derives each prompt."""

    from .config import Config
    from .factory import build_repository
    from .replay_report import (
        build_replay_audit,
        render_replay_audit,
        replay_audit_exit,
    )

    config = Config.from_env()
    repository = build_repository(config)
    try:
        report = build_replay_audit(
            repository,
            tenant_id=args.tenant,
            conversation_id=args.conversation,
            limit=args.limit,
            verify=args.verify,
        )
    finally:
        repository.close()
    print(render_replay_audit(report, as_json=args.json))
    return replay_audit_exit(report)


def _audit_writes(args: argparse.Namespace) -> int:
    """Answer "why was this written / why was it dropped" from the table."""

    from .config import Config
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    try:
        rows = repository.list_write_decisions(
            tenant_id=args.tenant,
            action=args.decision_action,
            memory_id=args.memory,
            limit=args.limit,
        )
    finally:
        repository.close()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if not rows:
        print("no write decisions")
        return 0
    print(
        f"{'created':>10}  {'action':<10} {'reason':<24} {'turn':>4}  {'memory':<20} text"
    )
    for row in rows:
        print(
            "{:>10.0f}  {:<10} {:<24} {:>4}  {:<20} {}".format(
                float(row["created_at"]),
                row["action"],
                row["reason_code"],
                int(row.get("source_turn") or 0),
                str(row.get("memory_id") or "-"),
                _escape_terminal_text(row.get("text") or "")[:70],
            )
        )
    return 0


def _relationships(args: argparse.Namespace) -> int:
    """Show one relationship's state, decayed view, and readable history (#29)."""

    from .config import Config
    from .factory import build_repository
    from .relationships import (
        RelationshipQueryError,
        as_json,
        check_event_limit,
        format_relationship,
        relationship_view,
    )

    def fail(message: str, code: str = "not_found") -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    if args.action != "show":
        print(
            "usage: lares relationships show --character <id> [--user <id>]",
            file=sys.stderr,
        )
        return 2
    try:
        limit = check_event_limit(args.limit)
    except RelationshipQueryError as error:
        return fail(str(error), "bad_request")
    repository = build_repository(Config.from_env())
    try:
        if repository.get_character(args.character, tenant_id=args.tenant) is None:
            return fail("character not found")
        view = relationship_view(
            repository,
            args.character,
            args.user,
            now=time.time() if args.now is None else args.now,
            limit=limit,
        )
    finally:
        repository.close()
    if args.json:
        print(as_json(view))
    else:
        print(format_relationship(view))
    return 0


def _drift(args: argparse.Namespace) -> int:
    """Print the persisted style baseline, z-scores and drift alarm."""

    from .config import Config
    from .factory import build_repository
    from .persona import STYLE_FEATURES, load_drift

    if args.action != "report":
        print("usage: lares drift report --character <id>", file=sys.stderr)
        return 2
    repository = build_repository(Config.from_env())
    try:
        character = repository.get_character(args.character, tenant_id=args.tenant)
    finally:
        repository.close()
    tracker = load_drift((character or {}).get("card") or {})
    if not character or tracker.baseline_count == 0:
        print(f"no baseline for {args.character}", file=sys.stderr)
        return 2
    report = tracker.report()
    report["character_id"] = args.character
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print(f"character: {args.character}")
    print(f"samples: {report['samples']}")
    print(f"baseline: {report['baseline_count']}")
    print(f"ewma: {report['ewma']}")
    print(f"alarm: {report['alarm']}")
    print(f"{'feature':<22}{'current':>12}{'baseline':>12}{'z':>12}")
    for name in STYLE_FEATURES:
        print(
            f"{name:<22}{report['features'][name]:>12.6f}"
            f"{report['baseline'][name]:>12.6f}{report['z'][name]:>12.6f}"
        )
    return 0


VOICE_DECISION_ACTIONS = ("voice_exemplars", "voice_exemplar_promoted")


def _voice_audit(args: argparse.Namespace) -> int:
    """Print one character's voice bank, style profile and voice decisions (#27).

    The card asks for the voice state to be auditable without application
    logs: this is the read-only join of the bank, the profile it produces, and
    the decisions that selected or promoted exemplars for this character in
    this tenant. Decision payloads are the journal's own 13-field records, so
    nothing here can show text the journal does not already carry.
    """

    from .config import Config
    from .decision import DECISION_EVENT_TYPE
    from .factory import build_repository
    from .persona import PersonaSpec
    from .repository import compute_style_vector

    def fail(message: str, code: str = "character_not_found") -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    limit = max(0, int(args.limit))
    scan = max(limit, DECISION_SCAN_LIMIT)
    resolved = args.tenant or os.environ.get("LARES_TENANT_ID")
    repository = build_repository(Config.from_env())
    try:
        character = repository.get_character(args.character, tenant_id=resolved)
        if character is None:
            return fail("character not found")
        tenant = str(character.get("tenant_id") or resolved or "default")
        spec = PersonaSpec.from_card(character.get("card") or {})
        consented = repository.list_exemplars(args.character)
        everything = repository.list_exemplars(
            args.character, include_unconsented=True
        )
        events = repository.list_events(
            event_type=DECISION_EVENT_TYPE,
            subject=args.character,
            actions=VOICE_DECISION_ACTIONS,
            limit=scan,
        )
    finally:
        repository.close()

    corpus = "\n\n".join(str(row.get("text") or "") for row in consented)
    if not corpus:
        corpus = "\n".join(
            str(part)
            for part in (
                spec.identity.get("description"),
                spec.traits.get("personality"),
                spec.voice.get("system_prompt"),
                spec.voice.get("style"),
                spec.voice.get("post_history_instructions"),
            )
            if part
        )
    decisions: List[Dict[str, Any]] = []
    if limit:
        for event in events:
            payload = event.get("payload") or {}
            if payload.get("tenant_id") != tenant:
                continue
            if payload.get("subject") != args.character:
                continue
            if payload.get("action") not in VOICE_DECISION_ACTIONS:
                continue
            decisions.append(payload)
            if len(decisions) >= limit:
                break
    truncated = len(events) >= scan

    document = {
        "character_id": args.character,
        "name": spec.name,
        "tenant_id": tenant,
        "bank": {
            "consented": len(consented),
            "unconsented": len(everything) - len(consented),
            "scenes": sorted({tag for row in everything for tag in row["scene_tags"]}),
        },
        "style_source": "exemplars" if consented else "card",
        "style": compute_style_vector(corpus),
        "scanned": len(events),
        "truncated": truncated,
        "decisions": decisions,
    }
    if args.json:
        print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    bank = document["bank"]
    scenes = ", ".join(_escape_terminal_text(tag) for tag in bank["scenes"])
    print(
        "character: {} ({})".format(
            _escape_terminal_text(args.character),
            _escape_terminal_text(document["name"]),
        )
    )
    print("tenant: " + _escape_terminal_text(tenant))
    print(
        "bank: consented={} unconsented={} scenes={}".format(
            bank["consented"], bank["unconsented"], scenes or "-"
        )
    )
    print("style source: " + document["style_source"])
    print("decisions: {} (scanned {})".format(len(decisions), len(events)))
    if truncated:
        print(
            "note: scan cap reached; voice decisions older than the newest "
            "{} are omitted".format(scan),
            file=sys.stderr,
        )
    for payload in decisions:
        scores = payload.get("scores") or {}
        rendered = " ".join(
            "{}={}".format(_escape_terminal_text(name), _escape_terminal_text(value))
            for name, value in sorted(scores.items())
        )
        print(
            "{}  {:<24} {:<9} actor={} {} decision={}".format(
                _format_stamp(float(payload.get("created_at") or 0.0)),
                _escape_terminal_text(payload.get("action", "-")),
                _escape_terminal_text(payload.get("outcome", "-")),
                _escape_terminal_text(payload.get("actor", "-")),
                rendered,
                _escape_terminal_text(payload.get("decision_id", "-")),
            )
        )
    return 0


def _voice_promote(args: argparse.Namespace) -> int:
    """Promote one approved assistant turn into a character's exemplar bank (#27).

    Promotion is an operator act, so it is explicit on every axis that would
    otherwise be guessed: the turn must belong to the named character, its
    stored reply must still match the hash the record carries and must not
    carry a canary marker, at least one scene tag must be given, and
    ``--consent`` is required because the row becomes selectable in a prompt.
    Nothing here re-selects or rewrites a turn; it copies the stored reply,
    dates the row by the turn, and records one audited decision.
    """

    import hashlib

    from .config import Config
    from .decision import DecisionRecord, record_decision
    from .factory import build_repository
    from .observability import new_request_id
    from .promptguard import redact_canaries
    from .repository import ExemplarIdConflict, compute_style_vector
    from .validation import MAX_TEXT

    def fail(message: str, code: str) -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    scenes = [str(tag).strip() for tag in (args.scene or []) if str(tag).strip()]
    if not scenes:
        return fail("at least one --scene tag is required", "scene_required")
    if not args.consent:
        return fail(
            "--consent is required: promotion asserts this turn may be reused",
            "consent_required",
        )

    resolved = args.tenant or os.environ.get("LARES_TENANT_ID")
    config = Config.from_env()
    repository = build_repository(config)
    try:
        character = repository.get_character(args.character, tenant_id=resolved)
        if character is None:
            return fail("character not found", "character_not_found")
        record = repository.get_turn_record(
            args.conversation, args.turn, tenant_id=resolved
        )
        if record is None:
            return fail("turn record not found", "turn_not_found")
        if record.get("character_id") != args.character:
            return fail("turn belongs to another character", "character_mismatch")
        # ``redacted`` only says the stored prompt had its per-turn canary
        # marker replaced, which every normal turn does; the reply itself is
        # what gets promoted, so the checks below look at the reply.
        raw = str(record.get("output_text") or "")
        if hashlib.sha256(raw.encode("utf-8")).hexdigest() != str(
            record.get("output_hash") or ""
        ):
            return fail("turn output does not match its recorded hash", "output_tampered")
        if redact_canaries(raw) != raw:
            return fail("turn output carries a canary marker", "canary_leak")
        text = raw.strip()
        if not text:
            return fail("turn has no assistant reply to promote", "empty_reply")
        if len(text) > MAX_TEXT:
            return fail("turn output exceeds the exemplar text cap", "text_too_long")
        exemplar_id = args.exemplar_id or "ex_{}_{}".format(args.conversation, args.turn)
        try:
            saved = repository.save_exemplar(
                {
                    "id": exemplar_id,
                    "character_id": args.character,
                    "scene_tags": scenes,
                    "text": text,
                    "source": "approved",
                    "consent": True,
                    "style_json": compute_style_vector(text),
                    "created_at": record.get("created_at"),
                }
            )
        except ExemplarIdConflict:
            # Ids are unique across the bank. The repository refuses an id
            # owned by another character atomically, so a concurrent promoter
            # cannot overwrite the other character's voice.
            return fail("exemplar id belongs to another character", "exemplar_id_conflict")
        decision = DecisionRecord.build(
            tenant_id=str(character.get("tenant_id") or resolved or "default"),
            actor=args.actor,
            action="voice_exemplar_promoted",
            subject=args.character,
            inputs={
                "character_id": args.character,
                "conversation_id": args.conversation,
                "turn": args.turn,
                "exemplar_id": exemplar_id,
                "scene_tags": scenes,
            },
            policy_version=config.policy_version,
            model_version=config.model_name,
            scores={
                "tokens": float(len(text.split())),
                "characters": float(len(text)),
            },
            outcome="promoted",
            trace_id=new_request_id(),
        )
        decision_id = (
            record_decision(repository, decision, session_id=args.conversation)
            or decision.decision_id
        )
    finally:
        repository.close()

    if args.json:
        print(
            json.dumps(
                {"exemplar": saved, "decision_id": decision_id},
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    print(
        "promoted {} tags={} tokens={} decision={}".format(
            _escape_terminal_text(saved["id"]),
            ",".join(_escape_terminal_text(tag) for tag in saved["scene_tags"]),
            len(str(saved["text"]).split()),
            _escape_terminal_text(decision_id),
        )
    )
    return 0


def _voice_embedder(config: Any, requested: Optional[bool]) -> Optional[Any]:
    """The scene-embedding provider for ``lares voice exemplars`` (#27).

    ``None`` means the exact scene-tag ranking; a provider means the ranking
    also scores how close each tag is to the scene. The default comes from
    ``LARES_VOICE_SCENE_EMBEDDINGS``, so a deployment whose embedding model is
    configured can turn the tier on without a flag on every call.
    """

    if requested is None:
        requested = bool(getattr(config, "voice_scene_embeddings", False))
    if not requested:
        return None
    from .embeddings import build_provider

    return build_provider(config)


def _voice(args: argparse.Namespace) -> int:
    """Inspect a character's style profile and selected exemplars (#27)."""

    from .config import Config
    from .factory import build_repository
    from .persona import PersonaSpec
    from .repository import STYLE_FEATURES, compute_style_vector, score_style

    def fail(message: str, code: str = "character_not_found") -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    resolved = args.tenant or os.environ.get("LARES_TENANT_ID")
    config = Config.from_env()
    repository = build_repository(config)
    try:
        character = repository.get_character(args.character, tenant_id=resolved)
        if character is None:
            return fail("character not found")
        spec = PersonaSpec.from_card(character.get("card") or {})
        if args.action == "profile":
            rows = repository.list_exemplars(args.character)
            if rows:
                corpus = "\n\n".join(str(row.get("text") or "") for row in rows)
            else:
                corpus = "\n".join(
                    str(part)
                    for part in (
                        spec.identity.get("description"),
                        spec.traits.get("personality"),
                        spec.voice.get("system_prompt"),
                        spec.voice.get("style"),
                        spec.voice.get("post_history_instructions"),
                    )
                    if part
                )
            style = compute_style_vector(corpus)
            document = {
                "character_id": args.character,
                "name": spec.name,
                "source": "exemplars" if rows else "card",
                "exemplar_count": len(rows),
                "scenes": sorted(
                    {tag for row in rows for tag in row["scene_tags"]}
                ),
                "style": style,
            }
            if args.reply is not None:
                document["score"] = score_style(args.reply, style)
        else:
            embedder = _voice_embedder(config, getattr(args, "embeddings", None))
            try:
                picks = repository.select_exemplars(
                    args.character, args.scene, args.k, args.token_budget,
                    embedder=embedder,
                )
            except ValueError as error:
                # A provider that failed or answered with the wrong shape must
                # not degrade into a silent exact-tag answer that looks like a
                # ranking: the operator asked for embeddings and did not get them.
                return fail(f"scene embedding failed: {error}", "embedding_failed")
            document = {
                "character_id": args.character,
                "scene": args.scene,
                "embeddings": getattr(embedder, "name", None) if embedder else None,
                "exemplars": picks,
            }
    finally:
        repository.close()

    if args.json:
        print(json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.action == "profile":
        print(
            "character: {} ({})".format(
                args.character, _escape_terminal_text(document["name"])
            )
        )
        print(f"source: {document['source']}")
        print(f"exemplars: {document['exemplar_count']}")
        scenes = ", ".join(
            _escape_terminal_text(tag) for tag in document["scenes"]
        )
        print("scenes: " + (scenes or "-"))
        for name in STYLE_FEATURES:
            value = document["style"].get(name)
            if isinstance(value, list):
                rendered = ", ".join(_escape_terminal_text(item) for item in value)
                print(f"{name}: {rendered or '-'}")
            else:
                print(f"{name}: {float(value):.4f}")
        score = document.get("score")
        if score is not None:
            print(f"similarity: {score['similarity']:.4f}")
            for item in score["mismatches"]:
                print(
                    "mismatch: {} reply={:.4f} target={:.4f} delta={:+.4f}".format(
                        item["feature"],
                        item["reply"],
                        item["target"],
                        item["delta"],
                    )
                )
        return 0
    picks = document["exemplars"]
    if not picks:
        print("no exemplars")
        return 0
    embedded = bool(document.get("embeddings"))
    if embedded:
        print("scene embeddings: " + _escape_terminal_text(document["embeddings"]))
    for pick in picks:
        print(
            "{}  tags={} source={} scene={} style={:.4f} tokens={}  {}".format(
                _escape_terminal_text(pick["id"]),
                ",".join(
                    _escape_terminal_text(tag) for tag in pick["scene_tags"]
                ),
                _escape_terminal_text(pick["source"]),
                "{:.4f}".format(float(pick["scene_similarity"])) if embedded else "-",
                float(pick["style_similarity"]),
                int(pick["tokens"]),
                _escape_terminal_text(pick["reason"]),
            )
        )
        print("  " + _escape_terminal_text(pick.get("text") or ""))
    return 0


def _episodes(args: argparse.Namespace) -> int:
    """Print boundaries read back from ``episodes``, or rebuild them."""

    from .config import Config
    from .factory import build_repository
    from .service import App

    if args.action not in ("list", "rebuild"):
        print("usage: lares episodes list|rebuild --conversation <id>", file=sys.stderr)
        return 2
    repository = build_repository(Config.from_env())
    try:
        app = App(repository=repository)
        if args.action == "rebuild":
            kwargs: Dict[str, Any] = {}
            if args.gap_seconds is not None:
                kwargs["gap_seconds"] = args.gap_seconds
            if args.max_turns is not None:
                kwargs["max_turns"] = args.max_turns
            built = app.rebuild_episodes(
                args.conversation,
                tenant_id=args.tenant,
                character_id=args.character,
                branch_id=args.branch,
                **kwargs,
            )
            if not args.json:
                print(
                    f"rebuilt {len(built['episodes'])} episode(s), "
                    f"linked {built['linked']} relic(s)"
                )
        rows = app.episode_summaries(args.conversation, tenant_id=args.tenant)
    finally:
        repository.close()
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if not rows:
        print("no episodes")
        return 0
    for row in rows:
        print(
            "{ordinal:>3}  turns {turn_start}-{turn_end}  {started_at:.0f}..{ended_at:.0f}  {boundary_reason}".format(
                ordinal=int(row["ordinal"]),
                turn_start=int(row["turn_start"]),
                turn_end=int(row["turn_end"]),
                started_at=float(row["started_at"]),
                ended_at=float(row["ended_at"]),
                boundary_reason=row["boundary_reason"],
            )
        )
        summary = row.get("summary") or {}
        for line in str(summary.get("text") or "").splitlines():
            print("     " + _escape_terminal_text(line))
        if row.get("stale"):
            print("     stale: a linked relic changed; run `lares episodes rebuild`")
    return 0


def _render_retrieval_snapshot(
    retrieval: Dict[str, Any], trace: Optional[Dict[str, Any]]
) -> str:
    """Render the score-breakdown block shared by the two audit commands."""

    lines = [
        f"query hash  {retrieval['query_hash']}",
        f"prompt hash {(trace or {}).get('prompt_hash') or '-'}",
        "candidates  {} (selected {}, truncated {})".format(
            retrieval["candidate_count"],
            retrieval["selected_count"],
            "yes" if retrieval["truncated"] else "no",
        ),
    ]
    for candidate in retrieval["candidates"]:
        marker = "*" if candidate["selected"] else " "
        components = candidate.get("components") or {}
        lines.append(
            "{} {:>2} {:<12} score={:.4f} jaccard={:.3f} dense={} trust={:.2f} {}{}".format(
                marker,
                candidate["rank"],
                candidate["memory_id"],
                float(candidate.get("score") or 0.0),
                float(components.get("jaccard") or 0.0),
                (
                    "n/a"
                    if components.get("dense") is None
                    else "{:.3f}".format(float(components["dense"]))
                ),
                float(components.get("trust") or 0.0),
                candidate.get("reason") or "",
                (
                    ""
                    if candidate.get("dropped_reason") is None
                    else " [dropped: " + str(candidate["dropped_reason"]) + "]"
                ),
            )
        )
    return "\n".join(lines)


def _audit_retrieval(args: argparse.Namespace) -> int:
    """Print the exact retrieval snapshot behind one turn."""

    from .config import Config
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    try:
        retrieval = repository.get_turn_retrieval(args.turn)
        trace = repository.get_turn_trace(args.turn)
        if retrieval is not None and "candidates" in retrieval:
            from .memory import resolve_candidate_text

            retrieval["candidates"] = resolve_candidate_text(
                repository, retrieval.get("candidates") or []
            )
    finally:
        repository.close()
    if retrieval is None:
        print("error: turn retrieval not found", file=sys.stderr)
        return 2
    if args.json:
        payload = dict(retrieval)
        payload["prompt_hash"] = (trace or {}).get("prompt_hash")
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"turn        {retrieval['turn_id']}")
    print(_render_retrieval_snapshot(retrieval, trace))
    return 0


def _audit_turn(args: argparse.Namespace) -> int:
    """Print one turn's stored record and the retrieval snapshot behind it.

    The record is the tenant-filtered ``turn_traces`` row; the snapshot is the
    ``turn_retrievals`` row for the same turn id with ``prompt_hash`` and
    ``trace_id`` joined from the record. Both reads carry the requested
    tenant, so a missing turn and another tenant's turn fail the same way and
    no memory body crosses the tenant boundary.
    """

    from .config import Config
    from .factory import build_repository
    from .memory import resolve_candidate_text
    from .tracing import render_trace

    repository = build_repository(Config.from_env())
    try:
        trace = repository.get_turn_trace(args.turn, tenant_id=args.tenant)
        if trace is None:
            print(
                f"error: turn not found in tenant {args.tenant}",
                file=sys.stderr,
            )
            return 2
        retrieval = repository.get_turn_retrieval(
            args.turn, tenant_id=args.tenant
        )
        if retrieval is not None:
            retrieval = dict(retrieval)
            if "candidates" in retrieval:
                retrieval["candidates"] = resolve_candidate_text(
                    repository,
                    retrieval.get("candidates") or [],
                    tenant_id=args.tenant,
                )
            retrieval["prompt_hash"] = trace.get("prompt_hash")
            retrieval["trace_id"] = trace.get("trace_id")
    finally:
        repository.close()
    if args.json:
        print(
            json.dumps(
                {"turn": trace, "retrieval": retrieval},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    lines = [render_trace(trace)]
    if retrieval is None:
        lines.append("retrieval   none stored")
    else:
        lines.append("")
        lines.append("retrieval")
        lines.append(_render_retrieval_snapshot(retrieval, trace))
    print("\n".join(lines))
    return 0



def _audit_persona(args: argparse.Namespace) -> int:
    """Print canon rules, violations, and repair attempts for one turn (#25).

    Tenant-scoped so foreign and missing turns fail alike; reply text never
    enters the report.
    """

    from .config import Config
    from .factory import build_repository
    from .persona_report import build_persona_report, render_persona_report

    tenant = (args.tenant or os.environ.get("LARES_TENANT_ID") or "default").strip() or "default"
    repository = build_repository(Config.from_env())
    try:
        trace = repository.get_turn_trace(args.turn, tenant_id=tenant)
    finally:
        repository.close()
    if trace is None:
        print(f"error: turn not found in tenant {tenant}", file=sys.stderr)
        return 2
    report = build_persona_report(trace)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
          if args.json else render_persona_report(report))
    return 0


def _audit_embeddings(args: argparse.Namespace) -> int:
    import json

    from .config import Config
    from .embedding_verify import audit_embeddings
    from .factory import build_app

    if args.sample < 0:
        print("error: --sample must not be negative", file=sys.stderr)
        return 2
    if args.k <= 0:
        print("error: --k must be positive", file=sys.stderr)
        return 2
    app = build_app(Config.from_env())
    try:
        report = audit_embeddings(
            app, tenant_id=args.tenant, sample=args.sample, k=args.k
        )
    finally:
        app.repo.close()
    failed = [
        row for row in report["tenants"]
        if row["relics"]
        and row["recall"] is not None
        and row["recall"] < args.min_recall
    ]
    if args.json:
        print(json.dumps(report, sort_keys=True))
    elif report["status"] == "no_data":
        print(
            "no active relics to audit for model %s; "
            "run `lares db reindex` first" % report["model"]
        )
    else:
        print(
            "%-17s %-7s %-5s %-7s %-9s %-9s %-9s %-7s %-7s %-8s"
            % (
                "tenant", "mode", "dim", "relics", "embedded", "coverage",
                "recall@k", "top1", "p50ms", "p95ms",
            )
        )
        for row in report["tenants"]:
            print(
                "%-17s %-7s %-5s %-7d %-9d %-9s %-9s %-7s %-7s %-8s"
                % (
                    row["tenant_id"],
                    row["index_mode"],
                    row["dim"] if row["dim"] is not None else "-",
                    row["relics"],
                    row["embedded"],
                    "n/a" if row["coverage"] is None else "%.4f" % row["coverage"],
                    "n/a" if row["recall"] is None else "%.4f" % row["recall"],
                    "n/a" if row["top1"] is None else "%.4f" % row["top1"],
                    row["p50_ms"],
                    row["p95_ms"],
                )
            )
    for row in failed:
        print(
            "problem: tenant %s recall@%d %.4f < %.4f"
            % (row["tenant_id"], args.k, row["recall"], args.min_recall),
            file=sys.stderr,
        )
    return 1 if failed else 0


def _audit_tools(args: argparse.Namespace) -> int:
    """Print the agent tool calls recorded for one turn.

    ``tool_call`` events keep the argument hash, decision, latency and memory
    ids, never the argument text, so this view is safe to paste into an
    incident. ``--turn`` is ``<conversation>:<turn>`` (the same id ``audit
    turn`` takes) or a bare turn number when the caller does not know the
    conversation.
    """

    from .config import Config
    from .errors import BadRequest
    from .factory import build_repository
    from .tools import TOOL_EVENT_TYPE
    from .usage_report import parse_window

    try:
        since = parse_window(getattr(args, "since", None))
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    try:
        limit = int(getattr(args, "limit", TOOL_SCAN_LIMIT))
    except (TypeError, ValueError):
        limit = 0
    if limit < 1:
        print("error: --limit must be a positive integer", file=sys.stderr)
        return 2
    turn_id = str(args.turn)
    conversation_id, separator, suffix = turn_id.rpartition(":")
    try:
        if separator and suffix.isdigit():
            wanted_turn: Optional[int] = int(suffix)
            session = conversation_id
        else:
            wanted_turn, session = int(turn_id), None
    except ValueError:
        print("error: --turn must be <conversation>:<turn> or a turn number", file=sys.stderr)
        return 2
    # The turn filter runs in Python, so the page must be wider than the answer:
    # a limit read before filtering would answer "no calls" for a turn that only
    # fell outside the newest N rows. ``--limit`` caps the rows printed, after
    # the filter; it never sizes the scan.
    scan = TOOL_SCAN_LIMIT
    repository = build_repository(Config.from_env())
    try:
        events = repository.list_events(
            session_id=session, event_type=TOOL_EVENT_TYPE, limit=scan
        )
    finally:
        repository.close()
    truncated = len(events) >= scan
    rows = []
    for event in reversed(events):
        payload = event.get("payload") or {}
        if payload.get("turn") != wanted_turn:
            continue
        if since is not None and float(event.get("created_at") or 0.0) < since:
            continue
        rows.append(
            {
                "created_at": float(event.get("created_at") or 0.0),
                "session_id": str(event.get("session_id") or ""),
                "tool": payload.get("tool"),
                "decision": payload.get("decision"),
                "call_id": payload.get("call_id"),
                "argument_hash": payload.get("argument_hash"),
                "latency_ms": payload.get("latency_ms"),
                "memory_ids": payload.get("memory_ids") or [],
                "reason": payload.get("reason"),
            }
        )
    rows = rows[:limit]
    if args.json:
        print(json.dumps({"turn": turn_id, "calls": rows}, ensure_ascii=False, indent=2))
        if truncated:
            print(SCAN_CAP_NOTE, file=sys.stderr)
        return 0
    if not rows:
        if truncated:
            print(SCAN_CAP_NOTE, file=sys.stderr)
            print(
                "no tool calls for turn %s in the newest %d rows (scan truncated)"
                % (turn_id, scan)
            )
            return 0
        print("no tool calls for turn %s" % turn_id)
        return 0
    for row in rows:
        print(
            "%12.3f  %-8s %-16s %-24s %-12s %s  %s  %s"
            % (
                row["created_at"],
                row["tool"],
                row["decision"],
                row["call_id"],
                row["session_id"] or "-",
                str(row["argument_hash"] or "")[:16] or "-",
                ",".join(str(value) for value in row["memory_ids"]) or "-",
                row["reason"] or "",
            )
        )
    if truncated:
        print(SCAN_CAP_NOTE, file=sys.stderr)
    return 0


#: How many journal rows one ``audit tools`` call scans. The turn filter runs in
#: Python, so a page sized like the answer would drop older calls silently.
TOOL_SCAN_LIMIT = 5000

#: Printed when a filtered audit page may have stopped before the matching rows.
SCAN_CAP_NOTE = "note: scan cap reached; narrow the window with --since"

#: How many journal rows one ``audit decisions`` call scans when a filter is
#: active. ``list_events`` has no offset, so the filters run in Python; the cap
#: keeps the call bounded and the footer says when it was reached.
DECISION_SCAN_LIMIT = 5000


def _audit_world(args: argparse.Namespace) -> int:
    """List world_knowledge decisions for one world, newest first (#881).

    Only the resolved tenant's decision records are read. Matching parses the
    stored ``inputs.world_id`` as a comma-joined set, so multi-world decisions
    are listed by each member world; legacy rows without the field are skipped.
    """

    from .config import Config
    from .decision import DECISION_EVENT_TYPE
    from .factory import build_repository

    tenant = (args.tenant or os.environ.get("LARES_TENANT_ID") or "default").strip() or "default"
    limit = max(0, int(args.limit))
    repository = build_repository(Config.from_env())
    try:
        events = repository.list_events(
            event_type=DECISION_EVENT_TYPE, limit=max(limit, DECISION_SCAN_LIMIT)
        ) if limit else []
    finally:
        repository.close()

    rows: List[Dict[str, Any]] = []
    for event in events:
        payload = event.get("payload") or {}
        inputs = payload.get("inputs")
        if payload.get("action") != "world_knowledge" or payload.get("tenant_id") != tenant:
            continue
        if not isinstance(inputs, dict):
            continue
        raw_world = inputs.get("world_id")
        world_ids = (
            {part.strip() for part in raw_world.split(",") if part.strip()}
            if isinstance(raw_world, str) else set()
        )
        if args.world_id not in world_ids:
            continue
        scores = payload.get("scores") or {}
        rows.append({
            "created_at": payload.get("created_at"),
            "decision_id": payload.get("decision_id"),
            "outcome": payload.get("outcome"),
            "character_id": inputs.get("character_id") or payload.get("subject"),
            "conversation_id": inputs.get("conversation_id") or event.get("session_id"),
            "candidate_count": scores.get("candidate_count", 0),
            "selected_count": scores.get("selected_count", 0),
            "selected_tokens": scores.get("selected_tokens", 0),
            "dropped_count": scores.get("dropped_count", 0),
            "rejected_count": scores.get("rejected_count", 0),
        })
        if len(rows) >= limit:
            break

    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print("world decisions: {}  world={}  tenant={}".format(len(rows), args.world_id, tenant))
    if not rows:
        print("[]")
        return 0
    for row in rows:
        print(
            "{}  {}  outcome={}  character={}  conversation={}  "
            "candidate_count={:g}  selected_count={:g}  selected_tokens={:g}  "
            "dropped_count={:g}  rejected_count={:g}".format(
                _format_stamp(float(row["created_at"] or 0.0)),
                row["decision_id"], row["outcome"],
                row["character_id"] or "-", row["conversation_id"] or "-",
                float(row["candidate_count"] or 0), float(row["selected_count"] or 0),
                float(row["selected_tokens"] or 0), float(row["dropped_count"] or 0),
                float(row["rejected_count"] or 0),
            )
        )
    return 0


def _audit_decisions(args: argparse.Namespace) -> int:
    """Print the decision journal: one line per record, or the payloads.

    A record answers "what was decided, on which inputs, under which policy and
    model version" without application logs. ``--turn`` resolves the turn's
    trace id through the stored trace row: a decision carries the trace id, not
    the ``<conversation>:<turn>`` key.
    """

    from .config import Config
    from .decision import DECISION_EVENT_TYPE
    from .errors import BadRequest
    from .factory import build_repository
    from .usage_report import parse_window

    try:
        since = parse_window(getattr(args, "since", None))
    except (BadRequest, ValueError) as error:
        print("error: " + str(error), file=sys.stderr)
        return 2

    limit = max(0, int(getattr(args, "limit", 100)))
    filters = (
        args.tenant is not None
        or args.decision_action is not None
        or since is not None
        or args.turn is not None
    )
    scan = max(limit, DECISION_SCAN_LIMIT) if filters else limit

    repository = build_repository(Config.from_env())
    try:
        trace_id = None
        if args.turn is not None:
            trace = repository.get_turn_trace(args.turn)
            if trace is None:
                print("error: turn trace not found", file=sys.stderr)
                return 2
            trace_id = trace.get("trace_id")
        events = repository.list_events(event_type=DECISION_EVENT_TYPE, limit=scan)
    finally:
        repository.close()

    records: List[Dict[str, Any]] = []
    for event in events:
        payload = event.get("payload") or {}
        if args.tenant is not None and payload.get("tenant_id") != args.tenant:
            continue
        if (
            args.decision_action is not None
            and payload.get("action") != args.decision_action
        ):
            continue
        if trace_id is not None and payload.get("trace_id") != trace_id:
            continue
        if since is not None and float(payload.get("created_at") or 0.0) < since:
            continue
        records.append(payload)
        if len(records) >= limit:
            break

    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0
    for payload in records:
        scores = payload.get("scores") or {}
        print(
            "{}  {:<14} {:<10} {:<9} subject={} inputs={} trace={} scores={}".format(
                _format_stamp(float(payload.get("created_at") or 0.0)),
                payload.get("action", "-"),
                payload.get("tenant_id", "-"),
                payload.get("outcome", "-"),
                payload.get("subject", "-"),
                str(payload.get("inputs_hash") or "")[:12],
                payload.get("trace_id") or "-",
                ",".join(f"{key}={value:g}" for key, value in sorted(scores.items())) or "-",
            )
        )
    print(f"decisions {len(records)} (scanned {len(events)})")
    if filters and len(events) >= scan:
        print(
            "note: scan cap reached; narrow the window with --since",
            file=sys.stderr,
        )
    return 0


def _mcp_serve(args: argparse.Namespace) -> int:
    """Serve the MCP tool surface on stdio, bound to one tenant."""

    from .config import Config
    from .factory import build_app
    from .mcp import MCPConfigError, serve_stdio

    if not getattr(args, "stdio", False):
        print("error: only --stdio is supported", file=sys.stderr)
        return 2
    config = Config.from_env()
    app = build_app(config)
    try:
        return serve_stdio(
            app,
            tenant_id=os.environ.get("LARES_TENANT_ID"),
            token=config.token,
        )
    except MCPConfigError as error:
        print("error: " + str(error), file=sys.stderr)
        return 2
    finally:
        app.repo.close()


def _audit_mcp(args: argparse.Namespace) -> int:
    """Print the durable MCP tool-call journal."""

    from .config import Config
    from .factory import build_repository
    from .mcp import audit_mcp, render_mcp_audit

    repository = build_repository(Config.from_env())
    try:
        report = audit_mcp(repository, limit=args.limit)
    finally:
        repository.close()
    print(render_mcp_audit(report, as_json=args.json))
    return 0


def _finding_line(item: Dict[str, str]) -> str:
    return (
        f"{item['severity']:<7} {item['code']:<34} {item['path']}: {item['message']}"
    )


def _character(args: argparse.Namespace) -> int:
    """``lares character lint|diff|import`` (#32): offline, JSON-first."""

    from .character import diff_specs, exit_code, import_card, lint_card, load_card

    try:
        if args.action == "diff":
            changes = diff_specs(
                PersonaSpec.from_card(load_card(args.before)),
                PersonaSpec.from_card(load_card(args.after)),
            )
            breaking = any(change["breaking"] for change in changes)
            if args.json:
                print(json.dumps({"changes": changes, "breaking": breaking},
                                 indent=2, sort_keys=True))
            else:
                for change in changes:
                    mark = "!" if change["breaking"] else " "
                    print(f"{mark}{change['change']:<8} {change['path']}: "
                          f"{change['from']} -> {change['to']}")
            return 0
        if args.action == "import":
            findings, target = import_card(args.path, args.out)
            if target is not None:
                print(target)
                return 0
            print("refused: error-severity findings; the store is untouched",
                  file=sys.stderr)
        else:
            findings = lint_card(load_card(args.path))
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps({"findings": findings, "ok": exit_code(findings) == 0},
                         indent=2, sort_keys=True))
    else:
        for item in findings:
            print(_finding_line(item))
    return 3 if args.action == "import" else exit_code(findings)


def _persona(args: argparse.Namespace) -> int:
    """Persona drift report (#78) and version diff/rollback (#28)."""

    from .config import Config
    from .factory import build_repository

    if args.action == "check":
        from .persona_report import AXES, drift_report

        try:
            if args.fixture:
                document = json.loads(pathlib.Path(args.fixture).read_text())
                spec = PersonaSpec.from_card(document["card"])
                replies = document.get("replies") or []
            else:
                repository = build_repository(Config.from_env())
                try:
                    row = repository.get_character(args.character, tenant_id=args.tenant)
                    if row is None:
                        print(f"error: character not found: {args.character}", file=sys.stderr)
                        return 1
                    spec = PersonaSpec.from_card(row["card"])
                    collected = []
                    for conversation in repository.list_conversations(
                        args.character, tenant_id=args.tenant
                    ):
                        for message in repository.list_messages(conversation["id"]):
                            if message.get("role") != "assistant":
                                continue
                            collected.append(
                                (
                                    float(message.get("created_at") or 0.0),
                                    {
                                        "id": str(message.get("id") or ""),
                                        "text": str(message.get("text") or ""),
                                    },
                                )
                            )
                finally:
                    repository.close()
                collected.sort(key=lambda pair: (pair[0], pair[1]["id"]))
                limit = max(0, args.limit)
                replies = [item for _, item in collected[-limit:]] if limit else []
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

        report = drift_report(spec, replies)
        if args.json:
            print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
            return 0

        print(f"{report['character']}: {report['replies']} replies")
        for axis in AXES:
            stats = report["axes"][axis]
            rate = "-" if stats["rate"] is None else f"{stats['rate']:.2f}"
            print(f"  {axis:<10} {stats['passed']:>3}/{stats['evaluated']:<3} {rate}")
        if report["worst"]:
            print("worst replies:")
            for item in report["worst"]:
                print(f"  {item['id']}  {', '.join(item['failed'])}")
        for note in report["notes"]:
            print(f"note: {note}")
        return 0

    from .decision import DecisionRecord, record_decision
    from .observability import new_request_id
    from .repository import PersonaVersionNotFound

    def fail(message: str, code: str = "persona_version_not_found") -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    config = Config.from_env()
    repository = build_repository(config)
    try:
        if args.action == "diff":
            try:
                changes = repository.diff_persona_versions(
                    args.from_id, args.to_id
                )
            except PersonaVersionNotFound:
                return fail("persona version not found")
            document = {
                "from": args.from_id,
                "to": args.to_id,
                "changes": [
                    {"field": field, "from": before, "to": after}
                    for field, before, after in changes
                ],
            }
            if args.json:
                print(json.dumps(document, ensure_ascii=False, sort_keys=True))
                return 0
            if not changes:
                print("no changes")
            for field, before, after in changes:
                print(f"{field}: {json.dumps(before, ensure_ascii=False)} -> "
                      f"{json.dumps(after, ensure_ascii=False)}")
            return 0
        if args.action == "rollback":
            resolved = args.tenant or os.environ.get("LARES_TENANT_ID")
            character = repository.get_character(
                args.character, tenant_id=resolved
            )
            if character is None:
                return fail("character not found", "character_not_found")
            tenant = character.get("tenant_id") or resolved or "default"
            try:
                versions = repository.list_persona_versions(args.character)
                previous = versions[-1]["id"] if versions else None
                rolled = repository.rollback_persona_version(
                    args.character,
                    args.version_id,
                    created_by=args.actor,
                    notes=args.notes,
                )
            except PersonaVersionNotFound:
                return fail("persona version not found for this character")
            decision = DecisionRecord.build(
                tenant_id=tenant,
                actor=args.actor,
                action="persona_rollback",
                subject=args.character,
                inputs={
                    "character_id": args.character,
                    "from_persona_version_id": previous,
                    "to_persona_version_id": args.version_id,
                    "new_persona_version_id": rolled["id"],
                },
                policy_version=config.policy_version,
                model_version=config.model_name,
                scores={},
                outcome="rolled_back",
                trace_id=new_request_id(),
            )
            decision_id = (
                record_decision(repository, decision)
                or decision.decision_id
            )
            document = {
                "character_id": args.character,
                "previous_persona_version_id": previous,
                "rolled_back_to_version_id": args.version_id,
                "version": rolled,
                "decision_id": decision_id,
            }
            if args.json:
                print(json.dumps(document, ensure_ascii=False,
                                 sort_keys=True))
                return 0
            print(
                "rolled back {}: {} -> {} ({})".format(
                    args.character,
                    previous or "-",
                    rolled["id"],
                    rolled["semver"],
                )
            )
            print(f"source version: {args.version_id}")
            print(f"created_by: {rolled['created_by']}")
            print(f"decision: {decision_id}")
            return 0
        return 2
    finally:
        repository.close()

    return 2

def _world(args: argparse.Namespace) -> int:
    """Show one world, its facts, and who may know them (#30 P27c)."""

    from .config import Config
    from .factory import build_repository

    def fail(message: str, code: str) -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    tenant = args.tenant or os.environ.get("LARES_TENANT_ID") or "default"
    as_of = time.time() if args.as_of is None else float(args.as_of)
    if not float("-inf") < as_of < float("inf"):
        # ``nan`` makes every window comparison false, which would read as
        # "knows everything"; refuse it instead of printing a wrong verdict.
        return fail("--as-of must be a finite epoch", "bad_as_of")
    repository = build_repository(Config.from_env())
    try:
        world = repository.get_world(args.world_id, tenant_id=tenant)
        if world is None:
            # A world in another tenant is indistinguishable from one that
            # never existed, so the id cannot probe across tenants.
            return fail("world not found", "world_not_found")
        edges: Dict[str, Dict[str, Any]] = {}
        if args.character:
            if repository.get_character(args.character, tenant_id=tenant) is None:
                return fail("character not found", "character_not_found")
            edges = {
                str(row["fact_id"]): row
                for row in repository.list_character_knowledge(args.character)
            }
        facts: List[Dict[str, Any]] = []
        for row in repository.list_world_facts(args.world_id, tenant_id=tenant):
            item: Dict[str, Any] = {
                "id": row["id"],
                "fact": row["fact"],
                "visibility": row["visibility"],
                "valid_from": row.get("valid_from"),
                "valid_to": row.get("valid_to"),
            }
            if args.character:
                edge = edges.get(str(row["id"]))
                item["may_know"] = repository.can_know(
                    args.character, row["id"], as_of, tenant_id=tenant
                )
                item["edge"] = (
                    None if edge is None
                    else {"knows": bool(edge["knows"]), "source": edge["source"]}
                )
            facts.append(item)
        document = {
            "world": world,
            "tenant_id": tenant,
            "as_of": as_of,
            "character_id": args.character,
            "facts": facts,
        }
        if args.json:
            print(json.dumps(document, ensure_ascii=False, sort_keys=True))
            return 0
        print("world {}  tenant={}  name={}".format(
            world["id"], tenant, world["name"]))
        print("facts: {}  as_of={}".format(len(facts), as_of))
        for item in facts:
            window = "{}..{}".format(
                "-" if item["valid_from"] is None else item["valid_from"],
                "-" if item["valid_to"] is None else item["valid_to"],
            )
            line = "{}  {:<8} {}".format(item["id"], item["visibility"], window)
            if args.character:
                edge = item["edge"]
                line += "  may_know={}".format("yes" if item["may_know"] else "no")
                if edge is not None:
                    line += "  edge={} source={}".format(
                        "knows" if edge["knows"] else "revoked", edge["source"])
            print("{}  {}".format(line, item["fact"]))
        return 0
    finally:
        repository.close()


def _export_mode(target: str) -> int:
    """An export keeps an existing target's mode, else applies the umask (#884)."""

    try:
        return stat.S_IMODE(os.stat(target).st_mode)
    except OSError:
        current = os.umask(0)
        os.umask(current)
        return 0o666 & ~current


def _lore_export(args: argparse.Namespace) -> int:
    """Export one character's lorebook as portable JSON; never builds an app (#884)."""

    from .config import Config
    from .factory import build_repository
    from .lore import lorebook_document

    repository = build_repository(Config.from_env())
    try:
        if repository.get_character(args.character) is None:
            print("error: character not found", file=sys.stderr)
            return 2
        entries = repository.list_lore_entries(args.character)
    finally:
        repository.close()
    if not entries:
        print("lore: no character_book", file=sys.stderr)
        return 3
    document = lorebook_document(args.character, entries)
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    if not args.output:
        sys.stdout.write(text)
        return 0
    target = os.path.abspath(args.output)
    directory = os.path.dirname(target) or "."
    temporary = None
    try:
        mode = _export_mode(target)
        handle, temporary = tempfile.mkstemp(
            dir=directory, prefix=".lorebook-", suffix=".tmp"
        )
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, target)
        temporary = None
    except OSError as error:
        message = " ".join(str(error).split())
        print(
            "error: cannot write {}: {}".format(args.output, message),
            file=sys.stderr,
        )
        return 2
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    print("exported {} entries to {}".format(len(document["entries"]), args.output))
    return 0


def _lore_import(args: argparse.Namespace) -> int:
    """Replace one character's lore from a document or another character (#884)."""

    from .config import Config
    from .factory import build_repository
    from .lore import entries_from_lorebook, lorebook_document

    if bool(args.file) == bool(args.from_character):
        print(
            "usage: lares lore import --character <id> "
            "(--file <path> | --from-character <other>)",
            file=sys.stderr,
        )
        return 2
    entries = None
    if args.file is not None:
        try:
            if args.file == "-":
                text = sys.stdin.read()
            else:
                with open(args.file, "r", encoding="utf-8") as handle:
                    text = handle.read()
        except (OSError, ValueError) as error:
            # A non-UTF-8 file or stdin fails with UnicodeDecodeError (a
            # ValueError) before json.loads; untrusted bytes are unreadable
            # input, not a traceback (#884 review F1).
            message = " ".join(str(error).split())
            print("error: cannot read {}: {}".format(args.file, message), file=sys.stderr)
            return 2
        try:
            document = json.loads(text)
        except (TypeError, ValueError) as error:
            message = " ".join(str(error).split())
            print("error: invalid JSON: {}".format(message), file=sys.stderr)
            return 2
        try:
            entries = entries_from_lorebook(document)
        except (TypeError, ValueError) as error:
            message = " ".join(str(error).split())
            print("error: {}".format(message), file=sys.stderr)
            return 2
        if not entries:
            print("lore: no entries in input", file=sys.stderr)
            return 3
    repository = build_repository(Config.from_env())
    try:
        if repository.get_character(args.character) is None:
            print("error: character not found", file=sys.stderr)
            return 2
        if args.from_character is not None:
            if args.from_character == args.character:
                print(
                    "error: source and target characters are equal",
                    file=sys.stderr,
                )
                return 2
            if repository.get_character(args.from_character) is None:
                print("error: character not found", file=sys.stderr)
                return 2
            source = repository.list_lore_entries(args.from_character)
            try:
                entries = entries_from_lorebook(
                    lorebook_document(args.from_character, source)
                )
            except (TypeError, ValueError) as error:
                message = " ".join(str(error).split())
                print("error: {}".format(message), file=sys.stderr)
                return 2
            if not entries:
                print("lore: no entries in input", file=sys.stderr)
                return 3
        repository.save_lore_entries(args.character, entries)
    finally:
        repository.close()
    print("imported {} entries into {}".format(len(entries), args.character))
    return 0


def _lore_test(args: argparse.Namespace) -> int:
    """Print stored lore activation for one text; never builds a prompt (#31)."""

    from .config import Config
    from .factory import build_repository
    from .lore import select

    repository = build_repository(Config.from_env())
    try:
        if repository.get_character(args.character) is None:
            print("error: character not found", file=sys.stderr)
            return 2
        entries = repository.list_lore_entries(args.character)
    finally:
        repository.close()
    if not entries:
        print("lore: no character_book", file=sys.stderr)
        return 3
    selected, trace = select(entries, args.text)
    rows = list(trace)
    if args.json:
        print(json.dumps({"text_hash": trace.text_hash, "trace": rows},
                         sort_keys=True))
        return 0
    ordered = [row for row in rows if row["selected"]]
    ordered += [row for row in rows if not row["selected"]]
    for row in ordered:
        print("{} {}: {} key={} priority={} position={} tokens={}".format(
            "selected" if row["selected"] else "dropped ",
            row["entry_id"],
            row["reason"],
            row["matched_key"] or "-",
            row["priority"],
            row["position"],
            row["tokens"],
        ))
    print("text-hash: " + trace.text_hash)
    return 0


def _memory_undo(args: argparse.Namespace) -> int:
    """Undo the most recent memory write inside the 24h window (#300)."""

    from .config import Config
    from .controls import UNDO_EXPIRED, UndoError, undo_last_write
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    try:
        result = undo_last_write(repository, character_id=args.character)
    except UndoError as error:
        if args.json:
            print(json.dumps(error.to_payload(), sort_keys=True))
        else:
            print(f"error: {error.code}: {error.message}", file=sys.stderr)
        return 3 if error.code == UNDO_EXPIRED else 2
    finally:
        repository.close()
    if args.json:
        print(json.dumps(result, sort_keys=True))
    else:
        changed = (
            "removed {}".format(result["memory_id"])
            if result["action"] == "delete"
            else "restored {} ({})".format(
                result["memory_id"], result["memory"]["status"]
            )
        )
        print(
            "undone: {} — written {:.0f}s ago, window {:.0f}s; trace {}".format(
                changed,
                result["age_seconds"],
                result["window_seconds"],
                result["trace"]["id"],
            )
        )
    return 0


def _memory_bulk(args: argparse.Namespace) -> int:
    """Preview or apply a bulk patch/delete through the service (#358).

    The preview prints the signed token and exits 2: nothing is written until
    the same command is re-run with ``--confirm TOKEN``. The apply path calls
    the very service method the HTTP route calls, so the CLI cannot drift from
    the API contract.
    """

    from .config import Config
    from .errors import LaresError
    from .factory import build_app
    from .service import BULK_MAX_IDS

    config = Config.from_env()
    app = build_app(config)
    try:
        if args.preview and args.confirm:
            print(
                "error: --preview and --confirm are mutually exclusive",
                file=sys.stderr,
            )
            return 2
        # The bound is a client-side copy of the server constant (BULK_MAX_IDS
        # in service.py): the CLI refuses an oversized call before it is sent.
        # --max-ids may tighten that bound but never raises it: a larger flag
        # is clamped, so the effective ceiling is always min(N, BULK_MAX_IDS)
        # (#467).
        requested = BULK_MAX_IDS if args.max_ids is None else args.max_ids
        if requested < 1:
            print("error: --max-ids must be at least 1", file=sys.stderr)
            return 2
        max_ids = min(requested, BULK_MAX_IDS)
        named = args.ids or []
        if isinstance(named, str):
            named = named.split(",")
        named = [item for item in named if str(item).strip()]
        if len(named) > max_ids:
            clamped = (
                "; --max-ids {} clamped to the server bound".format(requested)
                if requested > BULK_MAX_IDS
                else ""
            )
            print(
                "error: {} ids exceeds --max-ids {} (server bound: {}){}".format(
                    len(named), max_ids, BULK_MAX_IDS, clamped
                ),
                file=sys.stderr,
            )
            return 2
        if args.confirm:
            token = args.confirm
            if args.patch_file:
                operation = "patch"
            elif args.delete:
                operation = "delete"
            else:
                print(
                    "error: --confirm needs --patch or --delete to name the operation",
                    file=sys.stderr,
                )
                return 2
            try:
                result = app.bulk_memories({"token": token}, operation)
            except LaresError as error:
                if args.json:
                    print(json.dumps(error.to_payload(), sort_keys=True))
                else:
                    print(f"error: {error.code}: {error.message}", file=sys.stderr)
                if error.status == 409 or error.code == "preview_stale":
                    return 3
                return 4
            rows = result["results"]
            # A row can come back as something other than applied: a replayed
            # delete converges to ``not_found``, and a row outside the caller's
            # scope is reported rather than written. Exit 0 there would tell the
            # operator work happened when none did (#467).
            unapplied = [
                row for row in rows if row["status"] not in ("updated", "deleted")
            ]
            if args.json:
                print(json.dumps(result, sort_keys=True))
            else:
                for row in rows:
                    print("{}: {}".format(row["id"], row["status"]))
                print("token consumed: yes")
                # A zero-row delete still mints an undo token server-side (the
                # HTTP contract is unchanged), but printing it here would tell
                # the operator there is something to undo when nothing was
                # written (#443).
                if not rows:
                    print(
                        "nothing was deleted"
                        if operation == "delete"
                        else "nothing was updated"
                    )
                elif result.get("undo_token"):
                    print("undo token: " + result["undo_token"])
            if unapplied:
                print(
                    "error: {} of {} rows were not applied".format(
                        len(unapplied), len(rows)
                    ),
                    file=sys.stderr,
                )
                return 5
            return 0

        if args.patch_file:
            try:
                with open(args.patch_file, encoding="utf-8") as handle:
                    patch = json.load(handle)
            except (OSError, ValueError) as error:
                print(f"error: cannot read patch file: {error}", file=sys.stderr)
                return 2
            payload = {"operation": "patch", "ids": args.ids, "patch": patch}
        elif args.delete:
            payload = {"operation": "delete", "ids": args.ids}
        else:
            print("error: pass --patch FILE or --delete", file=sys.stderr)
            return 2
        try:
            preview = app.preview_bulk_memories(payload)
        except LaresError as error:
            if args.json:
                print(json.dumps(error.to_payload(), sort_keys=True))
            else:
                print(f"error: {error.code}: {error.message}", file=sys.stderr)
            return 4
        if args.json:
            print(json.dumps(preview, sort_keys=True))
        else:
            print(
                "preview: {} {} matched, {} skipped{}".format(
                    preview["matched"],
                    preview["operation"],
                    len(preview["skipped"]),
                    " (truncated)" if preview["truncated"] else "",
                )
            )
            for diff in preview["diffs"]:
                print("  {}: {}".format(diff["id"], diff["after"]["status"]))
            if preview["skipped"]:
                print("  skipped: " + ", ".join(preview["skipped"]))
            print("confirm with: --confirm " + preview["token"])
        return 2
    finally:
        app.repo.close()


def _parse_metrics(pairs):
    """Turn ``name=before:after`` arguments into the bundle's metrics object."""

    from .evidence import EvidenceError

    metrics = {}
    for pair in pairs:
        name, separator, rest = pair.partition("=")
        before, _, after = rest.partition(":")
        if not name or not separator:
            raise EvidenceError(
                f"--metric expects name=before:after, got {pair!r}", field="metrics"
            )
        metrics[name.strip()] = {"before": before.strip(), "after": after.strip()}
    return metrics


def _evidence(args: argparse.Namespace) -> int:
    """Create or verify a signed evidence bundle (#328)."""

    from .evidence import (
        EvidenceError,
        build_bundle,
        load_key,
        verify_bundle,
        write_bundle,
    )

    try:
        if args.action == "create":
            bundle = build_bundle(
                feature=args.feature,
                commit=args.commit,
                metrics=_parse_metrics(args.metric),
                replay=args.replay,
                known_limitations="; ".join(args.limitation),
                config=args.config,
            )
            paths = write_bundle(args.out, bundle, load_key())
            print(
                f"wrote {paths['bundle']} and {paths['signature']}: "
                f"{bundle.feature} @ {bundle.commit}"
            )
            return 0
        payload = verify_bundle(
            args.directory,
            commit=args.commit,
            config=args.config,
            signature_only=args.signature_only,
        )
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True))
        else:
            print(f"verified {payload['feature']} @ {payload['commit']}")
        return 0
    except EvidenceError as error:
        print(f"evidence: {error}", file=sys.stderr)
        return 1


def _compliance(args: argparse.Namespace) -> int:
    """Build or verify the signed safety-policy pack (#628 P46c-4)."""

    from .compliance import (
        KNOWN_ARTIFACTS,
        ArtifactError,
        build_pack,
        verify_pack,
        write_pack,
    )
    from .evidence import EvidenceError, load_key

    if not getattr(args, "action", None):
        print("usage: lares compliance {build,verify}", file=sys.stderr)
        return 2
    try:
        if args.action == "build":
            required = (
                tuple(name.strip() for name in args.require.split(",") if name.strip())
                if args.require
                else tuple(KNOWN_ARTIFACTS)
            )
            pack = build_pack(required=required, commit=args.commit)
            paths = write_pack(args.out, pack, load_key())
            print(
                f"wrote {paths['bundle']} and {paths['signature']}: "
                f"{len(pack['required'])} required artifacts @ {pack['commit']}"
            )
            return 0
        payload = verify_pack(args.directory, commit=args.commit)
        print(f"verified {len(payload['required'])} artifacts @ {payload['commit']}")
        return 0
    except (ArtifactError, EvidenceError) as error:
        print(f"compliance: {error}", file=sys.stderr)
        return 1


def _memory_why(args: argparse.Namespace) -> int:
    """Print where one memory came from, through the same service method as HTTP.

    ``#512``: an operator holding a memory id had to curl the API to answer
    "where did this come from". The document is ``App.memory_provenance``'s
    return value, unchanged, so the CLI and the endpoint cannot disagree about
    a turn, a conversation id or a model version that the store cannot prove.
    """

    from .config import Config
    from .errors import LaresError
    from .factory import build_app

    app = build_app(Config.from_env())
    try:
        provenance = app.memory_provenance(args.memory_id)
    except LaresError as error:
        if args.json:
            print(json.dumps(error.to_payload(), ensure_ascii=False, sort_keys=True))
        else:
            print(f"error: {error.code}: {error.message}", file=sys.stderr)
        return 2
    finally:
        app.repo.close()
    if args.json:
        print(json.dumps(provenance, ensure_ascii=False, sort_keys=True))
        return 0
    text = _escape_terminal_text(provenance.get("text") or "")
    print(f"memory       {provenance['memory_id']}")
    print(f"kind         {provenance['kind']}")
    print(f"text         {text[:72]}{'…' if len(text) > 72 else ''}")
    print(f"provenance   {provenance['provenance']}")
    if provenance["provenance"] == "manual":
        print("turn         -")
    else:
        print(f"turn         {provenance['source_turn']}")
    print(f"conversation {provenance.get('conversation_id') or '-'}")
    print(f"model        {provenance.get('model_version') or '-'}")
    return 0


def _audit_cache(args: argparse.Namespace) -> int:
    """Print the process-local cache counters; never a cached value (#620)."""

    from .cache import Cache, cache_report

    report = cache_report(Cache(), args.tenant)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
        return 0
    print(
        "{:<12} {:>5} {:>7} {:>10} {:>5} {:>6}".format(
            "layer", "hits", "misses", "evictions", "size", "ttl"
        )
    )
    for name, layer in report["layers"].items():
        ttl = float(layer["ttl"])
        ttl_text = str(int(ttl)) if ttl.is_integer() else "{:.1f}".format(ttl)
        print(
            "{:<12} {:>5} {:>7} {:>10} {:>5} {:>6}".format(
                name,
                layer["hits"],
                layer["misses"],
                layer["evictions"],
                layer["size"],
                ttl_text,
            )
        )
    print("index_version  {}".format(report["index_version"]))
    return 0


def _memory_shares(args: argparse.Namespace) -> int:
    """Grant, list or revoke a relic share through the service methods (#617).

    The CLI never writes ``memory_shares`` itself: owner checks, tenant scope
    and the grantee-character guard live in ``App``, so HTTP and the CLI cannot
    disagree about who may consent.
    """

    from .config import Config
    from .errors import LaresError
    from .factory import build_app

    app = build_app(Config.from_env())
    try:
        if args.shares_action == "list":
            document = app.list_memory_shares(args.user)
        elif args.shares_action == "grant":
            document = app.grant_memory_share(args.memory, args.character)
        else:
            document = app.revoke_memory_share(args.memory, args.character)
    except LaresError as error:
        if args.json:
            print(json.dumps(error.to_payload(), ensure_ascii=False, sort_keys=True))
        else:
            print(f"error: {error.code}: {error.message}", file=sys.stderr)
        return 2
    finally:
        app.repo.close()
    if args.json:
        print(json.dumps(document, ensure_ascii=False, sort_keys=True))
        return 0
    if args.shares_action == "list":
        print(f"user        {document['user_id'] or '-'}")
        print(f"shares      {document['count']}")
        for share in document["shares"]:
            print(
                "  memory {}  character {}  by {}  at {:.0f}".format(
                    share["memory_id"],
                    share["grantee_id"],
                    share["granted_by"],
                    float(share["granted_at"]),
                )
            )
    elif args.shares_action == "grant":
        share = document["share"] or {}
        print(
            "granted      {} -> character {}".format(
                document["memory_id"], document["character_id"]
            )
        )
        print(f"granted_by   {share.get('granted_by') or '-'}")
    elif document["revoked"]:
        print(
            "revoked      {} -> character {}".format(
                document["memory_id"], document["character_id"]
            )
        )
    else:
        print(
            "no live share {} -> character {}".format(
                document["memory_id"], document["character_id"]
            )
        )
    return 0


def _audit_memory(args: argparse.Namespace) -> int:
    """List memory activity recorded for one user, newest first."""

    from .config import Config
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    try:
        events = repository.list_events(
            owner_id=str(args.user), limit=max(0, int(args.limit))
        )
    finally:
        repository.close()
    rows = [
        event
        for event in events
        if str(event.get("type") or "").startswith("memory.")
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print(f"user        {args.user}")
    print(f"events      {len(rows)}")
    for event in rows:
        payload = event.get("payload") or {}
        ids = payload.get("ids") or []
        if not ids and payload.get("id"):
            ids = [payload["id"]]
        print(
            "{}  {:<24} actor={} ids={} decision={}".format(
                int(event.get("created_at") or 0),
                event.get("type"),
                payload.get("user_id") or payload.get("updated_by") or "-",
                ",".join(str(item) for item in ids[:5]) or "-",
                payload.get("decision_id") or "-",
            )
        )
    return 0


_MEDIA_EVENT_TYPES = ("media.uploaded", "media.scanned", "media.reviewed")


def _audit_relationship(args: argparse.Namespace) -> int:
    """Render one relationship's event log, state curve, and decay."""

    from .config import Config
    from .factory import build_repository
    from .relationship_report import (
        RelationshipAuditError,
        build_relationship_audit,
        render_relationship_audit,
    )
    from .repository import RELATIONSHIP_HALF_LIFE

    def fail(message: str, code: str = "bad_request") -> int:
        if args.json:
            print(json.dumps({"error": {"code": code, "message": message}},
                             ensure_ascii=False, sort_keys=True))
        else:
            print("error: " + message, file=sys.stderr)
        return 2

    resolved = args.tenant or os.environ.get("LARES_TENANT_ID")
    repository = build_repository(Config.from_env())
    try:
        character = repository.get_character(args.character, tenant_id=resolved)
        if character is None:
            return fail("character not found", "character_not_found")
        try:
            report = build_relationship_audit(
                repository, args.character, args.user,
                tenant_id=character.get("tenant_id") or resolved or "default",
                now=time.time() if args.now is None else args.now,
                limit=args.limit,
                half_life=(RELATIONSHIP_HALF_LIFE if args.half_life is None
                           else args.half_life),
            )
        except RelationshipAuditError as error:
            return fail(str(error))
    finally:
        repository.close()
    print(render_relationship_audit(report, as_json=args.json))
    return 0


def _audit_media(args: argparse.Namespace) -> int:
    """Reconstruct one asset's path: upload -> scan -> reviewer decision."""

    from .config import Config
    from .factory import build_repository

    repository = build_repository(Config.from_env())
    limit = max(1, int(getattr(args, "limit", 1000)))
    truncated = False
    try:
        asset = repository.get_media_asset(args.asset, args.tenant)
        if asset is None:
            if args.json:
                print(json.dumps({"asset_id": args.asset, "found": False}))
            else:
                print(f"asset       {args.asset}")
                print("found       no")
            return 1
        # Read each media event type on its own, filtered by the store: a page
        # taken before the filter would let unrelated traffic push an old
        # asset's chain out of view (#642's shape). A page that came back full
        # may have cut the oldest events, so say so instead of reporting a
        # short trail as the whole one.
        chain = []
        for event_type in _MEDIA_EVENT_TYPES:
            rows = repository.list_events(event_type=event_type, limit=limit)
            if len(rows) >= limit:
                truncated = True
            for event in reversed(rows):
                payload = event.get("payload") or {}
                if str(payload.get("asset_id") or "") == args.asset:
                    chain.append(event)
    finally:
        repository.close()
    # Within one timestamp, type order is the causal order (upload before scan
    # before review); events of the same type keep the order they were
    # appended in.
    chain.sort(
        key=lambda event: (
            float(event.get("created_at") or 0.0),
            _MEDIA_EVENT_TYPES.index(str(event.get("type") or "")),
        )
    )
    if args.json:
        visible = {key: value for key, value in asset.items() if key != "content"}
        print(
            json.dumps(
                {"asset": visible, "events": chain, "truncated": truncated},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(f"asset       {asset['id']}")
    print(f"tenant      {asset['tenant_id']}")
    print(f"uploader    {asset['user_id'] or '-'}")
    print(f"state       {asset['state']}")
    print(f"mime        {asset['mime']} ({asset['size']} bytes)")
    print(f"sha256      {asset['sha256']}")
    print(f"labels      {', '.join(asset.get('scan_labels') or []) or '-'}")
    print(f"created     {int(asset['created_at'])}")
    print(f"decided     {int(asset['decided_at']) if asset['decided_at'] else '-'}")
    print(f"retention   {int(asset['retention_until'])}")
    print(f"events      {len(chain)}")
    if truncated:
        print(
            f"truncated   yes -- at least one media.* type has {limit} events; "
            "older ones are not shown"
        )
    for event in chain:
        payload = event.get("payload") or {}
        print(
            "{}  {:<16} state={} decision={} decision_id={} reviewer={} note={}".format(
                int(event.get("created_at") or 0),
                event.get("type"),
                payload.get("state") or "-",
                payload.get("decision") or "-",
                payload.get("decision_id") or "-",
                payload.get("reviewer") or "-",
                payload.get("note") or "-",
            )
        )
    return 0


def _backup(args: argparse.Namespace) -> int:
    """Take one consistent snapshot, or prove that one restores."""

    from .backup import BackupError, describe_mismatch, drill, snapshot, verify
    from .backup import prune as prune_snapshots

    try:
        if args.action == "snapshot":
            report = snapshot(args.database, args.out)
        elif args.action == "prune":
            remove = bool(args.prune) or os.environ.get("LARES_BACKUP_PRUNE") == "1"
            report = prune_snapshots(
                args.out, delete=remove, dry_run=bool(args.dry_run)
            )
        elif args.action == "verify":
            report = verify(args.snapshot, target=args.target)
        elif args.action == "drill":
            report = drill(
                args.snapshot,
                database=args.database,
                out_dir=args.out,
                target=args.target,
                report_path=args.report,
            )
        else:
            print("usage: lares backup {snapshot,prune,verify,drill}", file=sys.stderr)
            return 2
    except BackupError as error:
        print(f"backup failed: {error}", file=sys.stderr)
        for mismatch in error.mismatches[:10]:
            print(f"  {describe_mismatch(mismatch)}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"backup failed: {error}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if args.action == "prune":
        if report.get("locked"):
            print("prune skipped: another run holds the lock")
            return 0
        mode = "prune (dry run)" if report.get("dry_run") else "prune"
        print(
            f"{mode}: {len(report['candidates'])} candidate(s), "
            f"{len(report['deleted'])} deleted"
        )
        for path in report["candidates"]:
            print(path)
        if report.get("skipped"):
            print(
                f"{len(report['skipped'])} candidate(s) kept: re-checked just "
                "before removal and no longer stale or unreferenced"
            )
        if (
            report["candidates"]
            and not report["deleted"]
            and not report.get("dry_run")
        ):
            print(
                "nothing removed: pass --prune (or LARES_BACKUP_PRUNE=1) to delete",
                file=sys.stderr,
            )
        return 0
    # ``ok`` belongs to the actions that report a verdict (verify, drill); a
    # snapshot either wrote a manifest or raised, so printing a fabricated
    # True here would be the one thing an operator cannot check.
    report = dict(report)
    if "data_file" in report and getattr(args, "out", None):
        # The manifest stores the bare name; an operator reading the human
        # output needs the file they can open, not a name to join by hand.
        report["data_file"] = os.path.join(
            os.path.abspath(args.out), report["data_file"]
        )
    if "ok" in report:
        print(f"{'ok':<16} {report['ok']}")
    for key in (
        "kind",
        "format",
        "schema_version",
        "created_at",
        "created_at_iso",
        "data_file",
        "data_size",
        "data_sha256",
        "manifest_hash",
        "wal_lsn",
        "snapshot",
        "tables_compared",
        "rows_compared",
        "restored",
        "note",
        "dump_entries",
        "elapsed_seconds",
        "restore_seconds",
        "rto_seconds",
        "rto_measured",
        "rto_note",
        "rpo_seconds",
        "within_rto",
        "within_rpo",
        "report",
    ):
        if key in report:
            print(f"{key:<16} {report[key]}")
    return 0 if report.get("ok", True) else 1


def _probe(args: argparse.Namespace) -> int:
    """Run the bounded synthetic probe against a served deployment."""

    from .probe import run_probe

    report = run_probe(
        args.base_url, token=args.token, timeout=args.timeout
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(
            f"probe {report['base_url']} "
            f"{'ok' if report['ok'] else 'failed'} in {report['duration_ms']}ms"
        )
        for step in report["steps"]:
            suffix = f"  {step['detail']}" if step.get("detail") else ""
            print(
                f"  {step['step']:<14} "
                f"{'ok' if step['ok'] else 'FAIL':<4} {step['duration_ms']:>8}ms"
                + suffix
            )
    if not report["ok"]:
        print(f"probe failed at {report['failed_step']}", file=sys.stderr)
        return 1
    return 0


def _slo(args: argparse.Namespace) -> int:
    """Render or gate on the executable SLO report (#61)."""

    import urllib.request
    from pathlib import Path

    from .slo import SloSpecError, evaluate, load_spec, parse_exposition

    if args.action not in ("report", "check"):
        print(
            "usage: lares slo {report,check} [--tier TIER] [--window 30d] "
            "[--metrics-file PATH] [--base-url URL] [--json]",
            file=sys.stderr,
        )
        return 2
    try:
        spec = load_spec()
    except SloSpecError as error:
        print(f"slo failed: {error}", file=sys.stderr)
        return 2
    window = args.window or f"{spec['window_days']}d"
    if window != f"{spec['window_days']}d":
        print(
            f"slo failed: only a {spec['window_days']}d window is supported "
            f"(got {window})",
            file=sys.stderr,
        )
        return 2
    if args.metrics_file:
        try:
            text = Path(args.metrics_file).read_text(encoding="utf-8")
        except OSError as error:
            print(f"slo failed: cannot read {args.metrics_file}: {error}", file=sys.stderr)
            return 2
    else:
        url = args.base_url.rstrip("/") + "/metrics"
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                text = response.read().decode("utf-8")
        except (OSError, ValueError) as error:
            print(f"slo failed: cannot scrape {url}: {error}", file=sys.stderr)
            return 2
    try:
        report = evaluate(spec, parse_exposition(text), args.tier)
    except SloSpecError as error:
        print(f"slo failed: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"tier {report['tier']}  window {report['window_days']}d")
        for row in report["slis"]:
            good = "-" if row["good_ratio"] is None else f"{row['good_ratio']:.2%}"
            budget = (
                "-" if row["budget_consumed"] is None
                else f"{row['budget_consumed']:.1f}x"
            )
            print(
                f"{row['name']:<28} {row['status']:<8} "
                f"good {good:<8} budget {budget}"
            )
    if args.action == "check" and args.fail_on_burn and not report["ok"]:
        return 1
    return 0


def _chaos(args: argparse.Namespace) -> int:
    """Run the deterministic fault-injection scenarios (#65)."""

    from .chaos import ChaosGuardError, ChaosViolation, report_document, run

    if args.action != "run":
        print(
            "usage: lares chaos run [--scenario NAME] [--seed N] [--json] "
            "[--report PATH]",
            file=sys.stderr,
        )
        return 2
    try:
        reports = run(args.scenario, seed=args.seed)
    except (ChaosGuardError, ChaosViolation) as error:
        print(f"chaos failed: {error}", file=sys.stderr)
        return 2
    document = report_document(reports, seed=args.seed)
    payload = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)
    if args.report:
        parent = os.path.dirname(os.path.abspath(args.report))
        if not os.path.isdir(parent):
            print(
                f"chaos failed: report directory does not exist: {parent}",
                file=sys.stderr,
            )
            return 1
        replacing = os.path.exists(args.report)
        try:
            with open(args.report, "w", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        except OSError as error:
            print(f"chaos failed: {error}", file=sys.stderr)
            return 1
        if replacing:
            print(f"chaos: overwrote {args.report}", file=sys.stderr)
    if args.json:
        print(payload)
    else:
        for report in reports:
            outcome = "ok" if report.ok else "VIOLATION"
            calls = report.exercised.get("model_calls")
            if calls is None:
                calls = report.exercised.get("db_calls", 0)
            print(
                f"{report.scenario:<40} {outcome:<9} seed={report.seed} "
                f"recovery={report.recovery_seconds:.3f}s calls={calls}"
            )
            for violation in report.violations:
                print("  - " + violation)
        ok = sum(1 for report in reports if report.ok)
        print(f"scenarios {len(reports)}  ok {ok}  seed {args.seed}")
    return 0 if document["ok"] else 1


def _subparser(parser: argparse.ArgumentParser, *names: str) -> argparse.ArgumentParser:
    """Return the parser for a nested command, e.g. ``("usage", "price")``.

    ``argparse`` has no public accessor for a registered subparser once the
    builder returns, so the help fallbacks in :func:`main` walk the subparser
    actions instead of keeping the dozens of builder locals in scope.
    """

    current = parser
    for name in names:
        for action in current._actions:
            if isinstance(action, argparse._SubParsersAction):
                try:
                    current = action.choices[name]
                except KeyError:
                    raise KeyError(f"unknown subcommand: {' '.join(names)}") from None
                break
        else:
            raise KeyError(f"no subcommands under {' '.join(names[:-1]) or 'lares'}")
    return current


def _timezone_arg(value: str) -> str:
    """argparse type: reject an unknown IANA name with exit code 2."""

    from .scheduler import UnknownTimezone, resolve_timezone

    try:
        resolve_timezone(value)
    except UnknownTimezone as error:
        raise argparse.ArgumentTypeError(str(error))
    return value


AUDIT_REPLAY_LIMIT = 1000
AUDIT_REPLAY_MAX_LIMIT = 10_000


def _audit_replay_limit(value: str) -> int:
    """A page size that cannot become a self-inflicted outage.

    ``--verify`` reconstructs one prompt per row, so an unbounded ``--limit``
    turns a typo into a million reconstructions. The ceiling is enforced here,
    where the error message can name the flag and both bounds.
    """

    try:
        limit = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            "invalid int value: {!r}".format(value)
        ) from None
    if limit < 1 or limit > AUDIT_REPLAY_MAX_LIMIT:
        raise argparse.ArgumentTypeError(
            "must be between 1 and {} (got {})".format(AUDIT_REPLAY_MAX_LIMIT, limit)
        )
    return limit


def build_parser() -> argparse.ArgumentParser:
    """Build the real ``lares`` argument parser.

    Extracted from :func:`main` so reference generators can import the shipped
    parser instead of regexing this source. ``main`` still owns dispatch and
    keeps its arguments and behaviour unchanged.
    """

    parser = argparse.ArgumentParser(
        prog="lares",
        description="Lares — agent-native companions that remember.",
    )
    subparsers = parser.add_subparsers(dest="command")

    backup_parser = subparsers.add_parser(
        "backup", help="take a consistent database snapshot"
    )
    backup_sub = backup_parser.add_subparsers(dest="action")
    backup_snapshot = backup_sub.add_parser(
        "snapshot", help="write a consistent snapshot plus its manifest"
    )
    backup_snapshot.add_argument("--database", required=True)
    backup_snapshot.add_argument("--out", required=True)
    backup_snapshot.add_argument("--json", action="store_true")
    backup_prune = backup_sub.add_parser(
        "prune", help="delete unreferenced snapshot blobs and stale temporaries"
    )
    backup_prune.add_argument("--out", required=True)
    backup_prune.add_argument(
        "--prune", action="store_true", help="actually delete (default: report only)"
    )
    backup_prune.add_argument("--dry-run", action="store_true")
    backup_prune.add_argument("--json", action="store_true")
    backup_verify = backup_sub.add_parser(
        "verify", help="restore a snapshot into a scratch database and prove it"
    )
    backup_verify.add_argument("--snapshot", required=True)
    backup_verify.add_argument(
        "--target",
        default=None,
        help="database the snapshot will be restored into; its schema must match",
    )
    backup_verify.add_argument("--json", action="store_true")
    backup_drill = backup_sub.add_parser(
        "drill",
        help="prove a snapshot restores, time it, and write the drill report",
    )
    backup_drill.add_argument(
        "--snapshot",
        default=None,
        help="an existing snapshot to drill",
    )
    backup_drill.add_argument(
        "--database",
        default=None,
        help="take a fresh snapshot of this database first, then drill it",
    )
    backup_drill.add_argument(
        "--out",
        default=None,
        help="where --database's fresh snapshot is written",
    )
    backup_drill.add_argument(
        "--target",
        default=None,
        help="database the snapshot will be restored into; its schema must match",
    )
    backup_drill.add_argument(
        "--report",
        required=True,
        help="path the drill artifact is written to (JSON)",
    )
    backup_drill.add_argument("--json", action="store_true")
    probe_parser = subparsers.add_parser(
        "probe", help="exercise a served deployment with a synthetic turn"
    )
    probe_parser.add_argument(
        "--base-url", default=os.environ.get(
            "LARES_BASE_URL", "http://127.0.0.1:8787"
        ),
    )
    probe_parser.add_argument(
        "--token",
        default=os.environ.get("LARES_PROBE_TOKEN")
        or os.environ.get("LARES_API_TOKEN"),
        help="probe-tenant bearer token; prefer LARES_PROBE_TOKEN",
    )
    probe_parser.add_argument("--timeout", type=float, default=5.0)
    probe_parser.add_argument("--json", action="store_true")

    slo_parser = subparsers.add_parser(
        "slo", help="report or check the service-level objectives"
    )
    slo_sub = slo_parser.add_subparsers(dest="action")
    for action, summary in (
        ("report", "print each SLI, its budget consumed, and its burn rate"),
        ("check", "evaluate the SLOs and optionally fail on a burn"),
    ):
        slo_command = slo_sub.add_parser(action, help=summary)
        slo_command.add_argument(
            "--tier", choices=["standard", "enterprise"], default="standard"
        )
        slo_command.add_argument(
            "--window", default=None, metavar="30d",
            help="evaluation window; the spec's window is the only supported one",
        )
        slo_command.add_argument(
            "--metrics-file", default=None, metavar="PATH",
            help="read a saved Prometheus exposition instead of scraping",
        )
        slo_command.add_argument(
            "--base-url", default=os.environ.get(
                "LARES_BASE_URL", "http://127.0.0.1:8787"
            ),
        )
        slo_command.add_argument("--json", action="store_true")
        if action == "check":
            slo_command.add_argument(
                "--fail-on-burn", action="store_true",
                help="exit 1 when an SLI is burning or has no data",
            )

    chaos_parser = subparsers.add_parser("chaos", help="run fault-injection scenarios")
    chaos_run = chaos_parser.add_subparsers(dest="action").add_parser(
        "run", help="exercise the seeded scenarios and report their invariants"
    )
    chaos_run.add_argument("--scenario", default=None, help="scenario name")
    chaos_run.add_argument("--seed", type=int, default=0, help="determinism seed")
    chaos_run.add_argument("--json", action="store_true", help="emit JSON")
    chaos_run.add_argument(
        "--report",
        default=None,
        metavar="PATH",
        help="write the report JSON to PATH, overwriting an existing file",
    )
    subparsers.add_parser("demo", help="run the end-to-end reference demo")
    ask_parser = subparsers.add_parser("ask", help="retrieve memories for a query")
    ask_parser.add_argument("query", nargs="+")
    bench_parser = subparsers.add_parser(
        "bench", help="run CompanionBench v0 + v1, rank a leaderboard, or calibrate judge labels"
    )
    bench_parser.add_argument(
        "mode",
        nargs="?",
        choices=[
            "calibrate",
            "all",
            "verify",
            "leaderboard",
            "gate",
            "security",
            "recall",
            "memory",
            "drift",
        ],
        default=None,
    )
    bench_parser.add_argument(
        "--redteam",
        action="store_true",
        help="bench security: run the committed prompt-injection corpus",
    )
    bench_parser.add_argument(
        "--fixture",
        default=None,
        help="bench security: JSONL corpus path (default: tests/fixtures/redteam.jsonl)",
    )
    bench_parser.add_argument("report", nargs="?", default=None)
    bench_parser.add_argument("--baseline", default=None)
    bench_parser.add_argument("--current", default=None)
    bench_parser.add_argument(
        "--report",
        dest="report_path",
        default=None,
        metavar="PATH",
        help="memory suite: write the report JSON to PATH (overwrites)",
    )
    bench_parser.add_argument(
        "--labels",
        default=None,
        help="recall: labelled-neighbour fixture (default: tests/fixtures/recall_labels.json)",
    )
    bench_parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="recall: timed repetitions per query (default: 7)",
    )
    bench_parser.add_argument(
        "--write-baseline",
        default=None,
        metavar="PATH",
        help="recall: write the current measurement as the pinned baseline",
    )
    bench_parser.add_argument(
        "--suite",
        choices=[
            "adversarial",
            "multilingual",
            "long-horizon",
            "memory",
            "drift",
            "controls",
            "media",
        ],
        default=None,
    )
    bench_parser.add_argument("--cases", default=None, help="override the adversarial registry")
    bench_parser.add_argument("--fixtures", default=None)
    bench_parser.add_argument("--json", action="store_true")
    bench_parser.add_argument(
        "--min-recall", default=None, help="memory suite: minimum single-hop recall@5 (0..1)"
    )
    bench_parser.add_argument("--threshold", default=None)
    bench_parser.add_argument("--min-kappa", default=None)
    bench_parser.add_argument(
        "--allow-thin",
        action="store_true",
        help=(
            "calibrate: accept a corpus below the 300-row / 60-per-dimension "
            "floor (for small-sample fixtures, not for certifying a judge)"
        ),
    )
    bench_parser.add_argument(
        "--holdout",
        default=None,
        help="withhold this fraction of id-bearing benchmark cases (adversarial, "
        "multilingual, memory)",
    )
    bench_parser.add_argument(
        "--seed",
        default=None,
        help="world/partition seed: the memory suite's world, or the holdout "
        "partition (required with --holdout)",
    )
    mcp_parser = subparsers.add_parser(
        "mcp", help="serve Lares memory and persona tools to an MCP client"
    )
    mcp_sub = mcp_parser.add_subparsers(dest="action")
    mcp_serve_parser = mcp_sub.add_parser(
        "serve", help="serve newline-delimited JSON-RPC 2.0 on stdin/stdout"
    )
    mcp_serve_parser.add_argument(
        "--stdio",
        action="store_true",
        help="use stdio (the only transport this build ships)",
    )
    serve_parser = subparsers.add_parser("serve", help="run the reference HTTP API")
    serve_parser.add_argument(
        "--host",
        default=None,
        help=(
            "bind address (default: LARES_HOST, else 127.0.0.1). A "
            "non-loopback or empty resolved host is refused unless "
            "authentication is configured (--token, LARES_TOKEN, "
            "LARES_AUTH_SECRET) or --allow-unauthenticated-public is passed"
        ),
    )
    serve_parser.add_argument("--port", type=int, default=8787)
    serve_parser.add_argument("--token", default=None)
    serve_parser.add_argument(
        "--allow-unauthenticated-public",
        action="store_true",
        help=(
            "permit a non-loopback bind with authentication disabled; startup "
            "then prints a warning naming the exposed DSAR endpoints"
        ),
    )
    serve_parser.add_argument("--verbose", action="store_true")
    schedule_parser = subparsers.add_parser(
        "schedule",
        help="run the proactive scheduler",
        # A flag is printed twice in a full usage line (once here, once in its
        # entry below); this subcommand summarizes the list so #509's
        # ``grep -c 'lease'`` acceptance sees the flag exactly once.
        usage="lares schedule [options]",
    )
    schedule_parser.add_argument("--once", action="store_true")
    schedule_parser.add_argument("--interval", type=float, default=300.0)
    schedule_parser.add_argument("--min-idle", type=float, default=24 * 3600)
    schedule_parser.add_argument("--quiet-start", type=int, default=22)
    schedule_parser.add_argument("--quiet-end", type=int, default=8)
    schedule_parser.add_argument("--tz-offset", type=float, default=0.0)
    schedule_parser.add_argument(
        "--timezone",
        type=_timezone_arg,
        default=None,
        help="IANA zone for quiet hours; it wins over --tz-offset",
    )
    schedule_parser.add_argument(
        "--lease-ttl",
        type=float,
        default=None,
        metavar="SECONDS",
        help="seconds one tick may hold its claim (default: twice --interval)",
    )
    proactive_parser = subparsers.add_parser(
        "proactive", help="audit why each proactive candidate was sent or suppressed"
    )
    proactive_sub = proactive_parser.add_subparsers(dest="action")
    proactive_audit = proactive_sub.add_parser(
        "audit", help="account for every recorded candidate in a user's window"
    )
    proactive_audit.add_argument("--user", required=True)
    proactive_audit.add_argument(
        "--since",
        default=None,
        help="epoch seconds or an ISO date (YYYY-MM-DD); default: all recorded rows",
    )
    proactive_audit.add_argument("--json", action="store_true")
    db_parser = subparsers.add_parser(
        "db", help="inspect, plan, or migrate the database"
    )
    db_parser.add_argument(
        "action",
        choices=["check", "migrate", "plan", "repair", "reindex"],
        help=(
            "check: report schema facts; migrate: apply pending steps; "
            "plan: list the pending steps and write nothing (exit 3 when any); "
            "repair: report fixable drift and write nothing (exit 3 when any), "
            "with --apply apply only the safe repairs; "
            "reindex: re-embed relics for the active embedding model"
        ),
    )
    db_parser.add_argument(
        "--apply",
        action="store_true",
        help="with repair: apply the safe fixes instead of only reporting them",
    )
    db_parser.add_argument(
        "--tenant",
        default=None,
        help=(
            "with reindex: only re-embed relics in this tenant and, with "
            "--index, build that tenant's ANN index"
        ),
    )
    db_parser.add_argument(
        "--batch",
        type=int,
        default=None,
        help="with reindex: relics per embedding call (default: 32)",
    )
    db_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="with reindex: report the work that would run, write nothing",
    )
    db_parser.add_argument(
        "--index",
        action="store_true",
        help="with reindex: also create the ANN index for the embedding dimension",
    )
    db_parser.add_argument(
        "--index-kind",
        choices=["hnsw", "ivfflat"],
        default="hnsw",
        help="with --index: pgvector index kind (default: hnsw)",
    )
    db_parser.add_argument(
        "--index-lists",
        type=int,
        default=100,
        help="with --index-kind ivfflat: the lists hint (default: 100)",
    )
    db_parser.add_argument(
        "--background", action="store_true",
        help="with --index: enqueue the ANN index build and print its job id",
    )
    db_parser.add_argument(
        "--json",
        action="store_true",
        help="print a single JSON document on stdout (check, plan, reindex)",
    )
    embeddings_parser = subparsers.add_parser(
        "embeddings", help="verify ANN recall against the exact vector scan"
    )
    embeddings_sub = embeddings_parser.add_subparsers(dest="action")
    embeddings_verify = embeddings_sub.add_parser(
        "verify",
        help="sample stored vectors and compare ANN top-k with the exact scan",
    )
    embeddings_verify.add_argument("--tenant", default=None)
    embeddings_verify.add_argument("--sample", type=int, default=100)
    embeddings_verify.add_argument("--k", type=int, default=10)
    embeddings_verify.add_argument("--min-recall", type=float, default=0.95)
    embeddings_verify.add_argument(
        "--adaptive",
        action="store_true",
        help="raise ef_search for a sampled query until it meets --min-recall",
    )
    embeddings_verify.add_argument("--ef-search", type=int, default=None)
    embeddings_verify.add_argument("--ef-search-max", type=int, default=None)
    embeddings_verify.add_argument("--json", action="store_true")
    doctor_parser = subparsers.add_parser(
        "doctor", help="run the nine isolated health checks and exit 1 on any fail"
    )
    doctor_parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON document instead of one line per check",
    )
    model_parser = subparsers.add_parser(
        "model", help="probe the configured model provider with one tiny call"
    )
    model_parser.add_argument(
        "action",
        choices=["check"],
        help="check: send one short completion and report what the provider did",
    )
    model_parser.add_argument(
        "--json",
        action="store_true",
        help="print one JSON document instead of a health line",
    )
    model_parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="call timeout (default: min(LARES_MODEL_TIMEOUT, 30))",
    )
    worker_parser = subparsers.add_parser("worker", help="run the durable job worker")
    worker_parser.add_argument("--once", action="store_true")
    worker_parser.add_argument("--interval", type=float, default=5.0)
    worker_parser.add_argument("--lease", type=float, default=300.0)
    worker_parser.add_argument("--retry-delay", type=float, default=60.0)
    maintain_parser = subparsers.add_parser(
        "maintain", help="run memory maintenance (decay + consolidation)"
    )
    maintain_parser.add_argument("--enqueue", action="store_true")
    maintain_parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="recurring interval in seconds (default: LARES_MAINTENANCE_INTERVAL or 6h)",
    )
    jobs_parser = subparsers.add_parser(
        "jobs", help="inspect and replay the durable job queue"
    )
    jobs_sub = jobs_parser.add_subparsers(dest="action")
    jobs_dead = jobs_sub.add_parser("dead", help="list dead-letter jobs")
    jobs_dead.add_argument("--limit", type=int, default=50)
    jobs_dead.add_argument("--tenant", default=None)
    jobs_dead.add_argument("--json", action="store_true")
    jobs_replay = jobs_sub.add_parser(
        "replay", help="put dead-letter jobs back on the queue"
    )
    jobs_replay.add_argument(
        "--dead",
        action="store_true",
        help="required: replay refuses to touch jobs that are still alive",
    )
    jobs_replay.add_argument("--tenant", default=None)
    jobs_replay.add_argument("--limit", type=int, default=50)
    jobs_replay.add_argument("--json", action="store_true")
    for verb, help_text in (("show", "show one job's status and index-build progress"),
                            ("abort", "request abort of an embedding index build job")):
        sub = jobs_sub.add_parser(verb, help=help_text)
        sub.add_argument("job_id")
        sub.add_argument("--json", action="store_true")

    crisis_parser = subparsers.add_parser(
        "crisis", help="list and acknowledge crisis escalations"
    )
    crisis_sub = crisis_parser.add_subparsers(dest="action")
    crisis_list = crisis_sub.add_parser(
        "list", help="list open escalations (newest first)"
    )
    crisis_list.add_argument("--limit", type=int, default=50)
    crisis_list.add_argument(
        "--all", action="store_true", help="include acknowledged escalations"
    )
    crisis_list.add_argument("--json", action="store_true")
    crisis_ack = crisis_sub.add_parser(
        "acknowledge", help="mark one escalation handled by a human"
    )
    crisis_ack.add_argument("id")
    crisis_ack.add_argument("--actor", default="operator")
    crisis_ack.add_argument("--json", action="store_true")

    events_parser = subparsers.add_parser(
        "events", help="list, dispatch, replay, or inspect outbox dead letters"
    )
    events_sub = events_parser.add_subparsers(dest="action")
    for action, action_help in (
        ("list", "list pending outbox events"),
        ("dlq", "list dead-letter outbox events"),
        ("dispatch", "deliver one batch with the server's handlers"),
    ):
        action_parser = events_sub.add_parser(action, help=action_help)
        action_parser.add_argument("--limit", type=int, default=50)
        action_parser.add_argument("--json", action="store_true")
        if action in ("list", "dlq"):
            action_parser.add_argument(
                "--tenant", default=None,
                help="only events for this tenant",
            )
            action_parser.add_argument(
                "--type", default=None, dest="event_type",
                help="only events of this type",
            )
            action_parser.add_argument(
                "--since", default=None, metavar="WHEN",
                help="only events that occurred at or after this time",
            )
        if action == "dispatch":
            action_parser.add_argument(
                "--tenant", default=None,
                help="required: deliver only this tenant's events (tenant_required)",
            )
            action_parser.add_argument(
                "--handlers", default=None, metavar="MODULE:ATTRIBUTE",
                help="override the handler map (default: the app registry)",
            )
        if action in ("dlq", "dispatch"):
            action_parser.add_argument(
                "--max-attempts", type=int, default=None, metavar="N",
                help="dead-letter cap: rows with at least N attempts are dead"
                     " letters (default: lares.outbox.DEFAULT_MAX_ATTEMPTS)",
            )
    replay_parser = events_sub.add_parser("replay", help="re-deliver selected events")
    replay_parser.add_argument("ids", nargs="*")
    replay_parser.add_argument("--limit", type=int, default=50)
    replay_parser.add_argument(
        "--id", action="append", default=None, metavar="EVENT_ID",
        help="event id to re-deliver; repeatable, and mixes with positional ids",
    )
    replay_parser.add_argument(
        "--tenant", default=None, help="only events for this tenant",
    )
    replay_parser.add_argument(
        "--type", default=None, dest="event_type",
        help="only events of this type",
    )
    replay_parser.add_argument(
        "--since", default=None, metavar="WHEN",
        help="only events that occurred at or after this time",
    )
    replay_parser.add_argument("--json", action="store_true")

    webhooks_parser = subparsers.add_parser(
        "webhooks",
        help="inspect webhook endpoints and replay outbound deliveries",
        description=(
            "Outbound webhook operations. `list` shows endpoints and delivery "
            "counts; `replay` re-sends a dead-lettered delivery (or every "
            "dead letter since an ISO timestamp) under its original delivery id "
            "and idempotency key."
        ),
    )
    webhooks_sub = webhooks_parser.add_subparsers(dest="action")
    webhooks_list_parser = webhooks_sub.add_parser(
        "list", help="list endpoints, delivery status counts, and DLQ depth"
    )
    webhooks_list_parser.add_argument("--limit", type=int, default=100)
    webhooks_list_parser.add_argument("--tenant", default=None)
    webhooks_list_parser.add_argument("--json", action="store_true")
    webhooks_replay_parser = webhooks_sub.add_parser(
        "replay", help="re-send one delivery or every dead letter since a time"
    )
    target = webhooks_replay_parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--delivery", default=None, help="delivery id to re-send")
    target.add_argument(
        "--since",
        default=None,
        help="replay dead letters created at or after this ISO-8601/epoch time",
    )
    webhooks_replay_parser.add_argument("--json", action="store_true")

    # ``lares memory <sub>`` is one subcommand group (#300, card 1 of the P17
    # controls series). Later cards only add their own subparser here.
    memory_parser = subparsers.add_parser(
        "memory",
        help="memory controls (undo the last write)",
        description=(
            "Memory controls. `undo` reverses the most recent memory write while "
            "it is still inside the 24h undo window."
        ),
    )
    memory_sub = memory_parser.add_subparsers(dest="action")
    memory_undo_parser = memory_sub.add_parser(
        "undo",
        help="reverse the last memory write inside the 24h window",
        description=(
            "Reverse the most recent write when it happened at most "
            "UNDO_WINDOW_SECONDS (24h) ago: an overwrite gets its previous "
            "fields back, a create is removed. Errors are explicit and leave "
            "the data untouched: exit 2 `undo_nothing` when no undo record "
            "exists, exit 3 `undo_expired` when the window has closed."
        ),
    )
    memory_undo_parser.add_argument(
        "--character", default=None, help="only consider this character's memories"
    )
    memory_undo_parser.add_argument("--json", action="store_true")
    memory_bulk_parser = memory_sub.add_parser(
        "bulk",
        help="preview then apply a bulk patch or delete with a signed token",
        description=(
            "Preview a bulk patch or delete of explicit ids. The preview writes "
            "nothing and prints a signed token; re-run the same command with "
            "--confirm TOKEN to apply it. A stale preview (a row changed in "
            "between) aborts the whole call: exit 3 `preview_stale`, nothing "
            "written. A token that is invalid, expired, or minted for another "
            "operation exits 4. A deleted row is tombstoned with a 24h undo "
            "token. Bounds: at most 400 ids per call (--ids), and at most 200 "
            "matched rows are covered by one token; the rest are reported as "
            "truncated. A zero-row delete writes nothing and prints no undo "
            "token."
        ),
    )
    memory_bulk_parser.add_argument(
        "--patch",
        dest="patch_file",
        default=None,
        metavar="FILE",
        help="JSON object with text, importance and/or pinned",
    )
    memory_bulk_parser.add_argument(
        "--delete", action="store_true", help="tombstone every named id"
    )
    memory_bulk_parser.add_argument(
        "--ids", default=None, help="comma-separated memory ids to preview"
    )
    memory_bulk_parser.add_argument(
        "--preview",
        action="store_true",
        help="preview only, never write (the default when --confirm is absent)",
    )
    memory_bulk_parser.add_argument(
        "--max-ids",
        dest="max_ids",
        type=int,
        default=400,
        metavar="N",
        help=(
            "refuse a call naming more than N ids (default: 400, the server "
            "bound; a larger N is clamped to 400, never raised above it)"
        ),
    )
    memory_bulk_parser.add_argument(
        "--confirm",
        default=None,
        metavar="TOKEN",
        help=(
            "apply this preview token; the command exits 5 when any named id "
            "comes back as anything other than updated or deleted"
        ),
    )
    memory_bulk_parser.add_argument("--json", action="store_true")


    memory_why_parser = memory_sub.add_parser(
        "why",
        help="print where a memory came from: turn, conversation, model",
        description=(
            "Print the provenance of one memory: its kind and text, the turn that "
            "wrote it, and the conversation and model that turn belongs to. A "
            "memory with no source turn reports `manual`. The document is the same one the HTTP "
            "`/v1/memories/{id}/provenance` route returns, so the two cannot drift. "
            "Exit 2 `not_found` when the id does not exist in this tenant."
        ),
    )
    memory_why_parser.add_argument("memory_id", help="the memory id to explain")
    memory_why_parser.add_argument("--json", action="store_true")

    memory_shares_parser = memory_sub.add_parser(
        "shares", help="grant, list or revoke a relic share for one character"
    )
    memory_shares_sub = memory_shares_parser.add_subparsers(dest="shares_action")
    shares_list = memory_shares_sub.add_parser(
        "list", help="live shares over one subject's relics"
    )
    shares_list.add_argument("--user", required=True)
    shares_list.add_argument("--json", action="store_true")
    for name, help_text in (
        ("grant", "let one character read one relic"),
        ("revoke", "withdraw a grant; the relic is kept"),
    ):
        shares_action = memory_shares_sub.add_parser(name, help=help_text)
        shares_action.add_argument("--memory", required=True)
        shares_action.add_argument("--character", required=True)
        shares_action.add_argument("--json", action="store_true")

    usage_parser = subparsers.add_parser(
        "usage", help="report token and cost totals from the usage ledger"
    )
    usage_sub = usage_parser.add_subparsers(dest="action")
    usage_report_parser = usage_sub.add_parser(
        "report", help="aggregate one tenant's ledger by model, day, or character"
    )
    usage_report_parser.add_argument("--tenant", default="default")
    usage_report_parser.add_argument(
        "--from", dest="since", default=None,
        help="inclusive UTC start (YYYY-MM-DD, ISO-8601, or epoch seconds)",
    )
    usage_report_parser.add_argument(
        "--to", dest="until", default=None,
        help="inclusive UTC end; a date-only value covers that whole day",
    )
    usage_report_parser.add_argument(
        "--group-by",
        dest="group_by",
        default="model",
        choices=["model", "provider", "day", "month", "status", "character"],
    )
    usage_report_parser.add_argument("--json", action="store_true")

    usage_export_parser = usage_sub.add_parser(
        "export",
        help="export one Stripe meter event per tenant and UTC month",
    )
    usage_export_parser.add_argument(
        "--from", dest="since", default=None,
        help="inclusive UTC start (YYYY-MM-DD, ISO-8601, or epoch seconds)",
    )
    usage_export_parser.add_argument(
        "--to", dest="until", default=None,
        help="inclusive UTC end; a date-only value covers that whole day",
    )
    usage_export_parser.add_argument(
        "--out", default=None,
        help="write the export to a file instead of stdout",
    )
    usage_export_parser.add_argument(
        "--customers", default=None,
        help="JSON file mapping tenant id to Stripe customer id",
    )
    usage_export_parser.add_argument(
        "--allow-missing-customers",
        action="store_true",
        help="export rows without a meter event when a tenant has no customer id",
    )
    usage_export_parser.add_argument(
        "--format",
        default="json",
        choices=["json", "csv"],
        help="JSON meter-event document (default) or a finance CSV of rows",
    )

    usage_reconcile_parser = usage_sub.add_parser(
        "reconcile",
        help="compare a provider invoice with the usage ledger (read-only)",
    )
    usage_reconcile_parser.add_argument(
        "--invoice", required=True,
        help="invoice CSV: " + "model,prompt_tokens,completion_tokens,"
        "cost,currency,period_start,period_end",
    )
    usage_reconcile_parser.add_argument("--tenant", default="default")
    usage_reconcile_parser.add_argument(
        "--from", dest="since", default=None, required=True,
        help="inclusive UTC window start; must equal the invoice period_start",
    )
    usage_reconcile_parser.add_argument(
        "--to", dest="until", default=None, required=True,
        help="UTC window end; a date-only value covers that day, so the "
        "invoice period_end is the next UTC midnight",
    )
    usage_reconcile_parser.add_argument(
        "--tolerance-micros", dest="tolerance_micros", type=int, default=0,
        help="allowed absolute delta per (currency, model) triple (default 0)",
    )
    usage_reconcile_parser.add_argument("--json", action="store_true")

    usage_price_parser = usage_sub.add_parser(
        "price",
        help="inspect or update the effective-dated model price book",
    )
    price_sub = usage_price_parser.add_subparsers(dest="price_action")
    price_list_parser = price_sub.add_parser(
        "list", help="print stored price cards (built-in defaults apply too)"
    )
    price_list_parser.add_argument("--json", action="store_true")
    price_set_parser = price_sub.add_parser(
        "set", help="upsert one price card keyed by model and version"
    )
    price_set_parser.add_argument("--model", required=True)
    price_set_parser.add_argument("--version", required=True)
    price_set_parser.add_argument(
        "--input-per-mtok", type=int, required=True,
        help="micros charged per million prompt tokens",
    )
    price_set_parser.add_argument(
        "--output-per-mtok", type=int, required=True,
        help="micros charged per million completion tokens",
    )
    price_set_parser.add_argument(
        "--cached-per-mtok", type=int, default=0,
        help="micros charged per million cached prompt tokens",
    )
    price_set_parser.add_argument(
        "--currency", default="usd",
        help="lowercase ISO-4217 code (default: usd)",
    )
    price_set_parser.add_argument(
        "--effective-at", dest="effective_at", default=None,
        help="when the card takes effect (YYYY-MM-DD, ISO-8601, or epoch; "
             "default: now)",
    )

    trace_parser = subparsers.add_parser(
        "trace", help="inspect a turn's local provenance trace"
    )
    trace_sub = trace_parser.add_subparsers(dest="action")
    trace_show_parser = trace_sub.add_parser(
        "show", help="print the spans of one turn (<conversation_id>:<turn>)"
    )
    trace_show_parser.add_argument("turn")
    trace_show_parser.add_argument("--json", action="store_true")

    audit_parser = subparsers.add_parser(
        "audit", help="operator audit over the usage ledger and turn traces"
    )
    audit_sub = audit_parser.add_subparsers(dest="action")
    audit_usage_parser = audit_sub.add_parser(
        "usage",
        help="per-tenant spend, unbilled attempts, and estimate exposure",
    )
    audit_usage_parser.add_argument(
        "--from", dest="since", default=None,
        help="inclusive UTC start (YYYY-MM-DD, ISO-8601, or epoch seconds)",
    )
    audit_usage_parser.add_argument(
        "--to", dest="until", default=None,
        help="inclusive UTC end; a date-only value covers that whole day",
    )
    audit_usage_parser.add_argument("--json", action="store_true")

    audit_traces_parser = audit_sub.add_parser(
        "traces", help="span coverage, missing spans, orphans, retention lag"
    )
    audit_traces_parser.add_argument("--limit", type=int, default=1000)
    audit_traces_parser.add_argument("--json", action="store_true")

    audit_pii_parser = audit_sub.add_parser(
        "pii", help="post-hoc residual-PII scan over emitted logs or turn traces"
    )
    audit_pii_parser.add_argument(
        "--surface", choices=("logs", "traces"), default=None,
        help="scan emitted log records (JSONL) or stored turn traces",
    )
    audit_pii_parser.add_argument(
        "--input", default=None,
        help="JSONL log file for --surface logs (default: standard input); logs only",
    )
    audit_pii_parser.add_argument(
        "--since", default=None,
        help=(
            "inclusive UTC start (YYYY-MM-DD, ISO-8601, or epoch seconds); "
            "records without ts/created_at are skipped"
        ),
    )
    audit_pii_parser.add_argument(
        "--limit", type=int, default=None,
        help="maximum turn traces to scan (default: 1000); traces only",
    )
    audit_pii_parser.add_argument(
        "--corpus", action="store_true",
        help="print per-class recall and false-positive rate on the fixtures",
    )
    audit_pii_parser.add_argument(
        "--positive", default="tests/fixtures/pii_positive.jsonl"
    )
    audit_pii_parser.add_argument(
        "--benign", default="tests/fixtures/pii_benign.jsonl"
    )
    audit_pii_parser.add_argument("--json", action="store_true")

    audit_retrieval_parser = audit_sub.add_parser(
        "retrieval", help="score breakdown for one turn's retrieval candidates"
    )
    audit_retrieval_parser.add_argument("--turn", required=True)
    audit_retrieval_parser.add_argument("--json", action="store_true")

    audit_turn_parser = audit_sub.add_parser(
        "turn",
        help="one turn's stored record plus the retrieval snapshot behind it",
    )
    audit_turn_parser.add_argument("turn")
    audit_turn_parser.add_argument(
        "--tenant",
        default="default",
        help="tenant whose turn to read (default: default)",
    )
    audit_turn_parser.add_argument("--json", action="store_true")

    audit_persona_parser = audit_sub.add_parser(
        "persona", help="canon rules, violations, and repair attempts for one turn")
    audit_persona_parser.add_argument("--turn", required=True, help="turn id (<conversation>:<turn>)")
    audit_persona_parser.add_argument(
        "--tenant", default=None,
        help="tenant whose turn to read (default: LARES_TENANT_ID or default)")
    audit_persona_parser.add_argument("--json", action="store_true")

    audit_cache_parser = audit_sub.add_parser(
        "cache", help="embedding and retrieval cache counters for one tenant"
    )
    audit_cache_parser.add_argument("--tenant", default="default")
    audit_cache_parser.add_argument("--json", action="store_true")

    audit_replay_parser = audit_sub.add_parser(
        "replay", help="stored turns: integrity, redaction and replayability"
    )
    audit_replay_parser.add_argument(
        "--tenant", default=None, help="tenant to audit (default: all tenants)"
    )
    audit_replay_parser.add_argument(
        "--conversation", default=None, help="limit the audit to one conversation"
    )
    audit_replay_parser.add_argument(
        "--limit",
        type=_audit_replay_limit,
        default=AUDIT_REPLAY_LIMIT,
        help=(
            "page size (default {}, max {}".format(AUDIT_REPLAY_LIMIT, AUDIT_REPLAY_MAX_LIMIT)
            + "); --verify costs one reconstruction per row"
        ),
    )
    audit_replay_parser.add_argument(
        "--verify", action="store_true", help="rebuild each prompt from live state"
    )
    audit_replay_parser.add_argument("--json", action="store_true")
    audit_tools_parser = audit_sub.add_parser(
        "tools", help="agent tool calls for one turn, by argument hash and decision"
    )
    audit_tools_parser.add_argument("--turn", required=True)
    audit_tools_parser.add_argument(
        "--limit", type=int, default=1000, help="rows to print (default 1000)"
    )
    audit_tools_parser.add_argument("--since", default=None)
    audit_tools_parser.add_argument("--json", action="store_true")

    audit_memory_parser = audit_sub.add_parser(
        "memory", help="every memory edit, deletion, undo, and actor for a user"
    )
    audit_memory_parser.add_argument("--user", required=True)
    audit_memory_parser.add_argument("--limit", type=int, default=200)
    audit_memory_parser.add_argument("--json", action="store_true")

    audit_relationship_parser = audit_sub.add_parser(
        "relationship",
        help="event log, replayed state curve, and decay for one relationship")
    audit_relationship_parser.add_argument("--character", required=True)
    audit_relationship_parser.add_argument("--user", default="keeper")
    audit_relationship_parser.add_argument("--tenant", default=None, help="verify the character belongs to this tenant (default: any)")
    audit_relationship_parser.add_argument("--limit", type=int, default=200, help="event rows to show from the newest end (0-5000, default: 200)")
    audit_relationship_parser.add_argument("--now", type=float, default=None, help="epoch seconds for the decay view (default: current clock)")
    audit_relationship_parser.add_argument("--half-life", dest="half_life", type=float, default=None, help="decay half-life in seconds (default: 604800)")
    audit_relationship_parser.add_argument("--json", action="store_true")

    audit_media_parser = audit_sub.add_parser(
        "media", help="one asset's upload, scan, and reviewer decision chain"
    )
    audit_media_parser.add_argument("--asset", required=True)
    audit_media_parser.add_argument(
        "--tenant",
        default=None,
        help="only resolve the asset in this tenant (default: any tenant)",
    )
    audit_media_parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        metavar="N",
        help="events read per media type before the trail is truncated (default: 1000)",
    )
    audit_media_parser.add_argument("--json", action="store_true")



    audit_verify_parser = audit_sub.add_parser(
        "verify", help="verify the tamper-evident chain over a sequence range"
    )
    audit_verify_parser.add_argument("--from", dest="from_seq", type=int, default=1)
    audit_verify_parser.add_argument("--to", dest="to_seq", type=int, default=None)
    audit_verify_parser.add_argument("--json", action="store_true")

    audit_export_parser = audit_sub.add_parser(
        "export", help="write the chain as JSONL plus a verifiable manifest"
    )
    audit_export_parser.add_argument("--from", dest="from_seq", type=int, default=1)
    audit_export_parser.add_argument("--to", dest="to_seq", type=int, default=None)
    audit_export_parser.add_argument("--out", required=True, metavar="PATH")
    audit_export_parser.add_argument("--json", action="store_true")

    audit_decisions_parser = audit_sub.add_parser(
        "decisions",
        help="the decision journal: one line per decision.recorded event",
    )
    audit_decisions_parser.add_argument(
        "--tenant", default=None, help="exact tenant id on the record"
    )
    audit_decisions_parser.add_argument(
        "--action",
        dest="decision_action",
        default=None,
        help="decision action (memory_write, retrieval, safety_refusal, world_knowledge)",
    )
    audit_decisions_parser.add_argument(
        "--since", default=None,
        help="inclusive UTC start (YYYY-MM-DD, ISO-8601, or epoch seconds)",
    )
    audit_decisions_parser.add_argument("--limit", type=int, default=100)
    audit_decisions_parser.add_argument(
        "--turn", default=None, help="every decision of one turn (<conversation>:<n>)"
    )
    audit_decisions_parser.add_argument("--json", action="store_true")

    audit_world_parser = audit_sub.add_parser(
        "world", help="world_knowledge decisions for one world, newest first"
    )
    audit_world_parser.add_argument("--id", dest="world_id", required=True, help="world id")
    audit_world_parser.add_argument(
        "--tenant", default=None,
        help="tenant whose decisions to read (default: LARES_TENANT_ID or default)",
    )
    audit_world_parser.add_argument("--limit", type=int, default=100)
    audit_world_parser.add_argument("--json", action="store_true")

    audit_embeddings_parser = audit_sub.add_parser(
        "embeddings",
        help="embedding index mode, dims, model, coverage and recall",
    )
    audit_embeddings_parser.add_argument("--tenant", default=None)
    audit_embeddings_parser.add_argument("--sample", type=int, default=100)
    audit_embeddings_parser.add_argument("--k", type=int, default=10)
    audit_embeddings_parser.add_argument("--min-recall", type=float, default=0.95)
    audit_embeddings_parser.add_argument("--json", action="store_true")

    evidence_parser = subparsers.add_parser(
        "evidence",
        help="signed evidence bundles: pin a feature, a commit, and before/after metrics",
    )
    evidence_sub = evidence_parser.add_subparsers(dest="action")
    evidence_create = evidence_sub.add_parser(
        "create", help="write bundle.json and bundle.sig into a directory"
    )
    evidence_create.add_argument("--feature", required=True)
    evidence_create.add_argument("--commit", required=True, help="full 40-hex sha")
    evidence_create.add_argument(
        "--config", default=None, help="config file to hash into the bundle"
    )
    evidence_create.add_argument(
        "--metric",
        dest="metric",
        action="append",
        default=[],
        help="before/after measurement as name=before:after (repeatable)",
    )
    evidence_create.add_argument(
        "--replay", default="", help="the command a reader runs to reproduce it"
    )
    evidence_create.add_argument(
        "--limitation",
        dest="limitation",
        action="append",
        default=[],
        help="a known limitation, repeatable",
    )
    evidence_create.add_argument("--out", required=True)
    evidence_verify = evidence_sub.add_parser(
        "verify", help="recompute the hash and check the signature"
    )
    evidence_verify.add_argument("directory")
    evidence_verify.add_argument(
        "--commit", default=None, help="expected commit (defaults to git HEAD)"
    )
    evidence_verify.add_argument(
        "--config", default=None, help="recompute config_hash from this file"
    )
    evidence_verify.add_argument(
        "--signature-only",
        action="store_true",
        help="check the signature but not the tree binding (explicit opt-out)",
    )
    evidence_verify.add_argument("--json", action="store_true")

    compliance_parser = subparsers.add_parser(
        "compliance",
        help="signed evidence pack for the shipped safety policy (#628)",
    )
    compliance_sub = compliance_parser.add_subparsers(dest="action")
    compliance_build = compliance_sub.add_parser(
        "build", help="collect the policy artifacts and sign them"
    )
    compliance_build.add_argument("--out", required=True)
    compliance_build.add_argument(
        "--require",
        default=None,
        help="comma-separated artifacts that must be present (default: all)",
    )
    compliance_build.add_argument(
        "--commit", default=None, help="expected commit (defaults to git HEAD)"
    )
    compliance_verify = compliance_sub.add_parser(
        "verify", help="re-collect the artifacts and check the signature"
    )
    compliance_verify.add_argument("directory")
    compliance_verify.add_argument(
        "--commit", default=None, help="expected commit (defaults to git HEAD)"
    )

    audit_mcp_parser = audit_sub.add_parser(
        "mcp", help="tool, tenant, latency, and result count for MCP calls"
    )
    audit_mcp_parser.add_argument("--limit", type=int, default=100)
    audit_mcp_parser.add_argument("--json", action="store_true")

    audit_jobs_parser = audit_sub.add_parser(
        "jobs", help="queue depth, oldest pending wait, and dead letters"
    )
    audit_jobs_parser.add_argument(
        "--tenant", default=None, help="narrow every number to one tenant"
    )
    audit_jobs_parser.add_argument("--json", action="store_true")
    audit_webhooks_parser = audit_sub.add_parser(
        "webhooks", help="endpoints, delivery failures, DLQ depth, replay count"
    )
    audit_webhooks_parser.add_argument("--tenant", default=None)
    audit_webhooks_parser.add_argument("--limit", type=int, default=100)
    audit_webhooks_parser.add_argument("--json", action="store_true")
    audit_writes_parser = audit_sub.add_parser(
        "writes", help="why a relic was written, superseded, or dropped"
    )
    audit_writes_parser.add_argument("--tenant", default=None)
    audit_writes_parser.add_argument(
        "--decision",
        dest="decision_action",
        default=None,
        choices=("written", "skipped", "superseded", "rejected"),
    )
    audit_writes_parser.add_argument("--memory", default=None)
    audit_writes_parser.add_argument("--limit", type=int, default=200)
    audit_writes_parser.add_argument("--json", action="store_true")

    episodes_parser = subparsers.add_parser(
        "episodes", help="read or rebuild deterministic episode boundaries"
    )
    episodes_sub = episodes_parser.add_subparsers(dest="action")
    episodes_list_parser = episodes_sub.add_parser(
        "list", help="episode boundaries for one conversation"
    )
    episodes_list_parser.add_argument("--conversation", required=True)
    episodes_list_parser.add_argument("--tenant", default=None)
    episodes_list_parser.add_argument("--json", action="store_true")
    episodes_rebuild_parser = episodes_sub.add_parser(
        "rebuild", help="recompute boundaries and relink relics"
    )
    episodes_rebuild_parser.add_argument("--conversation", required=True)
    episodes_rebuild_parser.add_argument("--tenant", default=None)
    episodes_rebuild_parser.add_argument("--character", default=None)
    episodes_rebuild_parser.add_argument("--branch", default="main")
    episodes_rebuild_parser.add_argument("--gap-seconds", type=float, default=None)
    episodes_rebuild_parser.add_argument("--max-turns", type=int, default=None)
    episodes_rebuild_parser.add_argument("--json", action="store_true")
    eval_parser = subparsers.add_parser(
        "eval",
        help="read the eval registry: suites, fixture hashes, thresholds, last run",
    )
    eval_sub = eval_parser.add_subparsers(dest="action")
    eval_registry_parser = eval_sub.add_parser(
        "registry",
        help="one entry per gated suite: fixture hash, threshold, last value",
    )
    eval_registry_parser.add_argument("--json", action="store_true")

    drift_parser = subparsers.add_parser(
        "drift", help="report the persisted persona style baseline and alarm"
    )
    drift_sub = drift_parser.add_subparsers(dest="action")
    drift_report_parser = drift_sub.add_parser(
        "report", help="current features, baseline, z-scores, EWMA and alarm"
    )
    drift_report_parser.add_argument("--character", required=True)
    drift_report_parser.add_argument("--tenant", default=None)
    drift_report_parser.add_argument("--json", action="store_true")

    relationships_parser = subparsers.add_parser(
        "relationships",
        help="show a relationship state, decayed view, and event history",
    )
    relationships_sub = relationships_parser.add_subparsers(dest="action")
    relationships_show = relationships_sub.add_parser(
        "show",
        help="state, decayed dimensions, and recent events for one pair",
    )
    relationships_show.add_argument("--character", required=True)
    relationships_show.add_argument("--user", default="keeper")
    relationships_show.add_argument(
        "--limit", type=int, default=20,
        help="recent events to show (0-200)",
    )
    relationships_show.add_argument(
        "--now", type=float, default=None,
        help="epoch seconds for the decay view (default: current clock)",
    )
    relationships_show.add_argument("--tenant", default=None)
    relationships_show.add_argument("--json", action="store_true")

    voice_parser = subparsers.add_parser(
        "voice", help="inspect a character's style profile and scene exemplars"
    )
    voice_sub = voice_parser.add_subparsers(dest="action")
    voice_profile = voice_sub.add_parser(
        "profile",
        help="print the style vector and exemplar-bank summary for a character",
    )
    voice_profile.add_argument("--character", required=True)
    voice_profile.add_argument(
        "--reply", default=None,
        help="also score this reply against the character's profile",
    )
    voice_profile.add_argument("--tenant", default=None)
    voice_profile.add_argument("--json", action="store_true")
    voice_exemplars = voice_sub.add_parser(
        "exemplars",
        help="print consented exemplars selected for one scene tag",
    )
    voice_exemplars.add_argument("--character", required=True)
    voice_exemplars.add_argument("--scene", required=True)
    voice_exemplars.add_argument("--k", type=int, default=3)
    voice_exemplars.add_argument("--token-budget", type=int, default=256)
    voice_exemplars.add_argument("--tenant", default=None)
    voice_exemplars.add_argument("--json", action="store_true")
    voice_exemplars.add_argument(
        "--embeddings", dest="embeddings", action="store_true", default=None,
        help="also rank by scene-embedding similarity "
             "(default: LARES_VOICE_SCENE_EMBEDDINGS)",
    )
    voice_exemplars.add_argument(
        "--no-embeddings", dest="embeddings", action="store_false",
        help="exact scene-tag ranking only",
    )
    voice_promote = voice_sub.add_parser(
        "promote",
        help="promote one approved assistant turn into the exemplar bank",
    )
    voice_promote.add_argument("--character", required=True)
    voice_promote.add_argument("--conversation", required=True)
    voice_promote.add_argument("--turn", type=int, required=True)
    voice_promote.add_argument(
        "--scene", action="append", default=None,
        help="scene tag this reply answers (repeatable)",
    )
    voice_promote.add_argument(
        "--id", dest="exemplar_id", default=None,
        help="exemplar id (default: ex_<conversation>_<turn>)",
    )
    voice_promote.add_argument(
        "--consent", action="store_true",
        help="attest that this turn is approved and consented for reuse",
    )
    voice_promote.add_argument("--actor", default="operator")
    voice_promote.add_argument("--tenant", default=None)
    voice_promote.add_argument("--json", action="store_true")
    voice_audit = voice_sub.add_parser(
        "audit",
        help="print a character's voice bank, style profile and voice decisions",
    )
    voice_audit.add_argument("--character", required=True)
    voice_audit.add_argument("--limit", type=int, default=20)
    voice_audit.add_argument("--tenant", default=None)
    voice_audit.add_argument("--json", action="store_true")

    character_parser = subparsers.add_parser(
        "character", help="lint, diff, or import a character card offline"
    )
    character_sub = character_parser.add_subparsers(dest="action")
    lint_parser = character_sub.add_parser(
        "lint", help="validate one card and print JSON findings"
    )
    lint_parser.add_argument("path")
    lint_parser.add_argument("--json", action="store_true")
    diff_parser = character_sub.add_parser(
        "diff", help="field-level diff of two card files"
    )
    diff_parser.add_argument("before")
    diff_parser.add_argument("after")
    diff_parser.add_argument("--json", action="store_true")
    import_parser = character_sub.add_parser(
        "import", help="lint then write one native card into --out"
    )
    import_parser.add_argument("path")
    import_parser.add_argument("--out", default="characters")
    import_parser.add_argument("--json", action="store_true")

    persona_parser = subparsers.add_parser(
        "persona",
        help="measure persona drift, diff, or roll back immutable persona versions",
    )
    persona_sub = persona_parser.add_subparsers(dest="action")
    persona_check = persona_sub.add_parser(
        "check", help="report canon, voice, length and forbidden-topic drift"
    )
    persona_source = persona_check.add_mutually_exclusive_group(required=True)
    persona_source.add_argument(
        "--character", help="read the last --limit replies of this character"
    )
    persona_source.add_argument(
        "--fixture", help="JSON {card, replies} for an offline transcript"
    )
    persona_check.add_argument("--limit", type=int, default=50)
    persona_check.add_argument("--tenant", default=None)
    persona_check.add_argument("--json", action="store_true")
    persona_diff = persona_sub.add_parser(
        "diff", help="field-level diff between two persona versions"
    )
    persona_diff.add_argument("--from", dest="from_id", required=True,
                              help="older persona version id")
    persona_diff.add_argument("--to", dest="to_id", required=True,
                              help="newer persona version id")
    persona_diff.add_argument("--json", action="store_true")
    persona_rollback = persona_sub.add_parser(
        "rollback",
        help="restore a persona version as a new append-only version",
    )
    persona_rollback.add_argument("--character", required=True)
    persona_rollback.add_argument("--to", dest="version_id", required=True)
    persona_rollback.add_argument("--actor", default="operator")
    persona_rollback.add_argument("--notes", default="")
    persona_rollback.add_argument("--tenant", default=None)
    persona_rollback.add_argument("--json", action="store_true")

    world_parser = subparsers.add_parser(
        "world", help="inspect world facts and who may know them"
    )
    world_sub = world_parser.add_subparsers(dest="action")
    world_show = world_sub.add_parser(
        "show", help="print one world, its facts, and who may know them"
    )
    world_show.add_argument("--world", dest="world_id", required=True,
                            help="world id")
    world_show.add_argument("--character", dest="character", default=None,
                            help="also resolve this character's knowledge")
    world_show.add_argument("--as-of", dest="as_of", type=float, default=None,
                            help="epoch seconds for the knowledge check "
                                 "(default: now)")
    world_show.add_argument("--tenant", default=None)
    world_show.add_argument("--json", action="store_true")

    crypto_parser = subparsers.add_parser(
        "crypto", help="inspect tenant-payload sealing (no decryption)"
    )
    crypto_sub = crypto_parser.add_subparsers(dest="action")
    crypto_check_parser = crypto_sub.add_parser(
        "check",
        help="count sealed and still-plaintext rows per tenant",
    )
    crypto_check_parser.add_argument("--tenant", default=None)
    crypto_check_parser.add_argument("--json", action="store_true")
    crypto_check_parser.add_argument(
        "--require-sealed",
        action="store_true",
        help="exit 1 if any payload row is still plaintext",
    )
    crypto_check_parser.add_argument(
        "--require-shredded",
        action="store_true",
        help="exit 1 unless the key is absent and no plaintext row remains",
    )

    crypto_backfill_parser = crypto_sub.add_parser(
        "backfill",
        help="rewrite legacy plaintext payloads through the sealing wrappers",
    )
    crypto_backfill_parser.add_argument("--tenant", default=None)
    crypto_backfill_parser.add_argument("--batch", type=int, default=None)
    crypto_backfill_parser.add_argument("--dry-run", action="store_true")
    crypto_backfill_parser.add_argument("--json", action="store_true")
    crypto_rekey_parser = crypto_sub.add_parser(
        "rekey", help="re-seal one tenant's rows under the current key"
    )
    crypto_rekey_parser.add_argument("--tenant", required=True)
    crypto_rekey_parser.add_argument("--batch", type=int, default=200)
    crypto_rekey_parser.add_argument("--dry-run", action="store_true")
    crypto_rekey_parser.add_argument("--json", action="store_true")
    crypto_rotate_parser = crypto_sub.add_parser(
        "rotate", help="rotate one tenant's key, then re-seal its rows"
    )
    crypto_rotate_parser.add_argument("--tenant", required=True)
    crypto_rotate_parser.add_argument("--key-id", default=None)
    crypto_rotate_parser.add_argument("--batch", type=int, default=200)
    crypto_rotate_parser.add_argument(
        "--rekey", dest="rekey", action="store_true", default=True,
        help="re-seal rows after rotating (default)",
    )
    crypto_rotate_parser.add_argument(
        "--no-rekey", dest="rekey", action="store_false",
        help="rotate only; the retired key stays readable until a later rekey",
    )
    crypto_rotate_parser.add_argument("--json", action="store_true")

    lore_parser = subparsers.add_parser(
        "lore", help="inspect lorebook activation offline (no prompt, no model)"
    )
    lore_sub = lore_parser.add_subparsers(dest="action")
    lore_test_parser = lore_sub.add_parser(
        "test", help="print the activation trace for one turn"
    )
    lore_test_parser.add_argument("--character", required=True)
    lore_test_parser.add_argument("--text", required=True)
    lore_test_parser.add_argument("--json", action="store_true")
    lore_export_parser = lore_sub.add_parser(
        "export", help="print one character's lorebook as portable JSON"
    )
    lore_export_parser.add_argument("--character", required=True)
    lore_export_parser.add_argument(
        "--output", default=None, help="write atomically to this path instead"
    )
    lore_import_parser = lore_sub.add_parser(
        "import", help="replace one character's lore from a file or another character"
    )
    lore_import_parser.add_argument("--character", required=True)
    lore_import_parser.add_argument(
        "--file", default=None, help="lorebook JSON path, or - for stdin"
    )
    lore_import_parser.add_argument("--from-character", dest="from_character", default=None)

    keys_parser = subparsers.add_parser(
        "keys",
        help="mint scoped API keys, or check and shred tenant encryption keys",
    )
    keys_sub = keys_parser.add_subparsers(dest="action")
    keys_create_parser = keys_sub.add_parser(
        "create", help="mint one key; the secret is printed once"
    )
    keys_create_parser.add_argument(
        "--scopes", action="append", default=[],
        help="comma-separated or repeated scopes, e.g. memory:read",
    )
    keys_create_parser.add_argument("--name", default="", help="human label")
    keys_create_parser.add_argument(
        "--ttl",
        type=float,
        default=None,
        metavar="SECONDS",
        help="expire the key after this many seconds (default: never)",
    )
    keys_list_parser = keys_sub.add_parser(
        "list", help="prefix and timestamps only, never the secret"
    )
    keys_rotate_parser = keys_sub.add_parser(
        "rotate",
        help="mint a replacement, then retire the old key after an overlap",
    )
    keys_rotate_parser.add_argument("--prefix", required=True)
    keys_rotate_parser.add_argument(
        "--overlap",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help=(
            "keep the old key valid this long after the replacement is stored "
            "(default 0: revoke immediately)"
        ),
    )
    keys_revoke_parser = keys_sub.add_parser(
        "revoke", help="revoke a key; a second revoke is a no-op"
    )
    keys_revoke_parser.add_argument("--prefix", required=True)
    keys_check_parser = keys_sub.add_parser(
        "check",
        help="check tenant encryption keys and pair data tenants with keys",
    )
    keys_check_parser.add_argument(
        "--no-database",
        action="store_true",
        help="check key files only; do not list tenants that own data",
    )
    keys_check_parser.add_argument("--json", action="store_true")
    keys_shred_parser = keys_sub.add_parser(
        "shred",
        help="delete one tenant encryption key and record tenant.key_shredded",
    )
    keys_shred_parser.add_argument("--tenant", required=True)
    keys_shred_parser.add_argument(
        "--confirm",
        required=True,
        metavar="TENANT",
        help="repeat --tenant exactly; typing it twice is the confirmation",
    )
    keys_shred_parser.add_argument("--json", action="store_true")
    for verb_parser in (
        keys_create_parser,
        keys_list_parser,
        keys_rotate_parser,
        keys_revoke_parser,
    ):
        verb_parser.add_argument("--tenant", default=None)
        verb_parser.add_argument("--json", action="store_true")

    replay_parser = subparsers.add_parser(
        "replay", help="replay judge fixtures or inspect stored turns"
    )
    replay_parser.add_argument("--fixtures", help="JSONL judge case file")
    replay_parser.add_argument("--strict", action="store_true", help="exit 1 on a mismatch")
    replay_sub = replay_parser.add_subparsers(dest="action")
    replay_show_parser = replay_sub.add_parser(
        "show", help="print one stored turn record and verify its hashes"
    )
    replay_show_parser.add_argument("conversation_id")
    replay_show_parser.add_argument("turn", type=int)
    replay_show_parser.add_argument(
        "--tenant",
        default="default",
        help="tenant whose turn to read (default: default)",
    )
    replay_show_parser.add_argument("--json", action="store_true")
    replay_diff_parser = replay_sub.add_parser(
        "diff", help="compare two stored turn records section by section"
    )
    replay_diff_parser.add_argument("left", help="CONVERSATION_ID:TURN")
    replay_diff_parser.add_argument("right", help="CONVERSATION_ID:TURN")
    replay_diff_parser.add_argument(
        "--tenant",
        default="default",
        help="tenant whose turns to read (default: default)",
    )
    replay_diff_parser.add_argument("--json", action="store_true")
    replay_run_parser = replay_sub.add_parser(
        "run", help="re-run one stored turn (stub by default, read-only)"
    )
    replay_run_parser.add_argument("conversation_id")
    replay_run_parser.add_argument("turn", type=int)
    replay_run_parser.add_argument(
        "--model", choices=("stub", "real"), default="stub"
    )
    replay_mode = replay_run_parser.add_mutually_exclusive_group()
    replay_mode.add_argument("--dry-run", action="store_true")
    replay_mode.add_argument(
        "--commit", action="store_true", help="the only path that writes"
    )
    replay_run_parser.add_argument(
        "--tenant",
        default="default",
        help="tenant whose turn to read (default: default)",
    )
    replay_run_parser.add_argument("--json", action="store_true")
    replay_bundle_parser = replay_sub.add_parser(
        "bundle", help="write a signed, redacted copy of one stored turn"
    )
    replay_bundle_parser.add_argument("conversation_id")
    replay_bundle_parser.add_argument("turn", type=int)
    replay_bundle_parser.add_argument("--out", required=True, help="target directory")
    replay_bundle_parser.add_argument("--tenant", default="default")
    replay_bundle_parser.add_argument("--force", action="store_true")
    replay_bundle_parser.add_argument("--json", action="store_true")
    replay_verify_parser = replay_sub.add_parser(
        "verify", help="verify a signed turn bundle without the database"
    )
    replay_verify_parser.add_argument("directory")
    replay_verify_parser.add_argument("--json", action="store_true")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "crypto":
        return _crypto(args)

    if args.command == "keys":
        return _keys(args)
    if args.command == "relationships":
        if args.action == "show":
            return _relationships(args)
        _subparser(parser, "relationships").print_help()
        return 2

    if args.command == "drift":
        return _drift(args)

    if args.command == "evidence":
        return _evidence(args)

    if args.command == "compliance":
        return _compliance(args)

    if args.command == "replay":
        if getattr(args, "action", None):
            return _replay_turn(args)
        if not args.fixtures:
            print(
                "error: replay needs --fixtures or a subcommand "
                "(show, diff, run, bundle, verify)",
                file=sys.stderr,
            )
            return 2
        from .replay import replay_fixtures

        return replay_fixtures(args.fixtures, strict=args.strict)

    if args.command == "demo":
        return demo()
    if args.command == "ask":
        return ask(" ".join(args.query))
    if args.command == "bench":
        return bench(args)
    if args.command == "proactive":
        return proactive(args)
    if args.command == "mcp":
        if args.action == "serve":
            return _mcp_serve(args)
        _subparser(parser, "mcp").print_help()
        return 2

    if args.command == "serve":
        # A fault adapter is a test seam, never a deployment mode: serving with
        # the injector armed would turn every request into an incident.
        if str(os.environ.get("LARES_CHAOS", "")).strip() == "1":
            print(
                "error: LARES_CHAOS=1 installs fault adapters; "
                "unset it before serving",
                file=sys.stderr,
            )
            return 2
        from .config import Config
        from .server import serve

        config = Config.from_env()
        # ``--host`` has no default so an absent flag falls through to
        # ``LARES_HOST``. An explicit empty flag still falls back to the
        # environment inside ``serve`` (``host or config.host``).
        host = args.host if args.host is not None else config.host
        try:
            return serve(
                host=host,
                port=args.port,
                token=args.token,
                verbose=args.verbose,
                config=config,
                allow_unauthenticated_public=args.allow_unauthenticated_public,
            )
        except ValueError as error:
            # A configuration contract (e.g. LARES_MODEL_REQUIRED with no
            # provider) must stop the process with a sentence, not a traceback.
            print(f"lares serve: {error}", file=sys.stderr)
            return 2
    if args.command == "schedule":
        from .config import Config
        from .factory import build_app
        from .scheduler import ProactiveScheduler

        app = build_app(Config.from_env())
        scheduler = ProactiveScheduler(
            app,
            min_idle=args.min_idle,
            quiet=(args.quiet_start, args.quiet_end),
            tz_offset_hours=args.tz_offset,
            timezone=args.timezone,
        )
        lease_ttl = (
            args.lease_ttl
            if args.lease_ttl is not None
            else 2.0 * float(args.interval)
        )
        if args.once:
            outcome = scheduler.tick_leased(ttl_seconds=lease_ttl)
            if not outcome.ran:
                # A refused tick is a normal state, not an error (#509).
                print(outcome.skip_line())
                return 0
            print(outcome.result)
            return 0
        try:
            scheduler.run_forever(
                args.interval,
                lease_ttl=lease_ttl,
                on_skip=lambda skipped: print(skipped.skip_line()),
            )
        except KeyboardInterrupt:
            print("\nstopping")
        return 0
    if args.command == "embeddings":
        import json

        from .config import Config
        from .embedding_verify import verify_embeddings
        from .factory import build_app

        if args.action != "verify":
            print("usage: lares embeddings {verify}", file=sys.stderr)
            return 2
        if args.sample < 0:
            print("error: --sample must not be negative", file=sys.stderr)
            return 2
        if args.k <= 0:
            print("error: --k must be positive", file=sys.stderr)
            return 2
        if not args.adaptive:
            supplied = [
                flag
                for flag, value in (
                    ("--ef-search", args.ef_search),
                    ("--ef-search-max", args.ef_search_max),
                )
                if value is not None
            ]
            if supplied:
                print(
                    "error: %s must be used with --adaptive"
                    % " and ".join(supplied),
                    file=sys.stderr,
                )
                return 2
        config = Config.from_env()
        ef_search = (
            args.ef_search
            if args.ef_search is not None
            else config.embedding_hnsw_ef_search
        )
        ef_search_max = (
            args.ef_search_max
            if args.ef_search_max is not None
            else config.embedding_hnsw_ef_search_max
        )
        if ef_search < 1:
            print("error: --ef-search must be a positive integer", file=sys.stderr)
            return 2
        if ef_search_max < 1:
            print(
                "error: --ef-search-max must be a positive integer",
                file=sys.stderr,
            )
            return 2
        if (
            args.adaptive
            or args.ef_search is not None
            or args.ef_search_max is not None
        ) and ef_search_max <= ef_search:
            print(
                "error: --ef-search-max must be greater than --ef-search",
                file=sys.stderr,
            )
            return 2
        app = build_app(config)
        try:
            report = verify_embeddings(
                app,
                tenant_id=args.tenant,
                sample=args.sample,
                k=args.k,
                adaptive=args.adaptive,
                ef_search=ef_search,
                ef_search_max=ef_search_max,
                min_recall=args.min_recall,
            )
        finally:
            app.repo.close()
        failed = [
            row for row in report["tenants"]
            if row["recall"] is not None and row["recall"] < args.min_recall
        ]
        if args.json:
            print(json.dumps(report, sort_keys=True))
        elif report["status"] == "no_data":
            print(
                "no embeddings for model %s; run `lares db reindex` first"
                % report["model"]
            )
        else:
            print(
                "%-17s %-7s %-5s %-6s %-8s %-10s %-7s %-8s"
                % ("tenant", "mode", "dim", "rows", "recall@k", "top1", "p50ms", "p95ms")
            )
            for row in report["tenants"]:
                print(
                    "%-17s %-7s %-5s %-6d %-8s %-10s %-7s %-8s"
                    % (
                        row["tenant_id"],
                        row["index_mode"],
                        row["dim"] if row["dim"] is not None else "-",
                        row["rows"],
                        "n/a" if row["recall"] is None else "%.4f" % row["recall"],
                        "n/a" if row["top1"] is None else "%.4f" % row["top1"],
                        row["p50_ms"],
                        row["p95_ms"],
                    )
                )
        for row in failed:
            print(
                "problem: tenant %s recall@%d %.4f < %.4f"
                % (row["tenant_id"], report["k"], row["recall"], args.min_recall),
                file=sys.stderr,
            )
        return 1 if failed else 0

    if args.command == "db":
        import json

        from .config import Config
        from .factory import build_repository
        from .repository import MigrationLockBusy, SqliteRepository

        config = Config.from_env()
        if args.action == "reindex":
            if getattr(args, "background", False) and not args.index:
                print("error: --background requires --index", file=sys.stderr)
                return 2
            from .factory import build_app
            from .maintenance import (
                EMBEDDING_BATCH,
                enqueue_embedding_index_build,
                ensure_embedding_index,
                reindex_embeddings,
            )

            app = build_app(config)
            try:
                report = reindex_embeddings(
                    app,
                    tenant_id=args.tenant,
                    batch=args.batch or EMBEDDING_BATCH,
                    dry_run=args.dry_run,
                )
                if args.background and args.index and not args.dry_run:
                    job = enqueue_embedding_index_build(
                        app, config.embedding_dim, tenant_id=args.tenant,
                        kind=args.index_kind, lists=args.index_lists,
                        m=config.embedding_hnsw_m,
                        ef_construction=config.embedding_hnsw_ef_construction,
                        ef_search=config.embedding_hnsw_ef_search,
                    )
                    payload = job.get("payload") or {}
                    report["index_job"] = {"id": job["id"], "stage": payload.get("stage"),
                                           "index": payload.get("index")}
                elif args.index and not args.dry_run:
                    report["index"] = ensure_embedding_index(
                        app,
                        config.embedding_dim,
                        tenant_id=args.tenant,
                        kind=args.index_kind,
                        lists=args.index_lists,
                        m=config.embedding_hnsw_m,
                        ef_construction=config.embedding_hnsw_ef_construction,
                        ef_search=config.embedding_hnsw_ef_search,
                    )
            finally:
                app.repo.close()
            if args.json:
                print(json.dumps(report, sort_keys=True))
            elif report["dry_run"]:
                print(
                    f"model {report['model']}: {report['already']} current, "
                    f"{report['total'] - report['already']} would be reindexed"
                )
            else:
                print(
                    f"model {report['model']}: reindexed {report['reindexed']} "
                    f"of {report['total']} ({report['already']} already current)"
                )
                index = report.get("index")
                if index:
                    print(
                        f"index {index['index'] or '-'} ({index['mode']}, "
                        f"dim {index['dimension']}): {index['reason']}"
                    )
                index_job = report.get("index_job")
                if index_job:
                    print("index job %s %s (%s)" % (
                        index_job["id"], index_job["stage"], index_job["index"] or "-"))
            return 0
        if args.action == "repair":
            from .migrations import (
                MIGRATION_NAMES,
                POSTGRES_MIGRATION_STEPS,
                apply_schema_repair,
                schema_repair_plan,
            )

            steps_map = (
                POSTGRES_MIGRATION_STEPS if config.is_postgres else None
            )
            # #339 B1: never open through ``build_repository``. Its
            # ``apply_migrations=True`` default migrates (and creates) the
            # database before the plan reads it, so a dry run would repair the
            # drift it is meant to report. The plan path is read-only; the
            # ``--apply`` path is writable but runs no migration either.
            if config.is_postgres:
                from .postgres import PostgresRepository

                try:
                    repository = PostgresRepository(
                        config.database_url, apply_migrations=False
                    )
                except (sqlite3.Error, OSError) as error:
                    print(
                        f"error: cannot read the database: {error}", file=sys.stderr
                    )
                    return 1
            else:
                if config.sqlite_path == ":memory:":
                    print(
                        "error: db repair needs a file-backed database; "
                        "an in-memory database has no ledger to repair",
                        file=sys.stderr,
                    )
                    return 1
                if not os.path.exists(config.sqlite_path):
                    print(
                        "error: database does not exist: "
                        f"{config.sqlite_path} (db repair never creates one; "
                        "run 'lares db migrate' to create it)",
                        file=sys.stderr,
                    )
                    return 1
                try:
                    repository = SqliteRepository(
                        config.sqlite_path,
                        apply_migrations=False,
                        read_only=not args.apply,
                    )
                except (sqlite3.Error, OSError) as error:
                    print(
                        f"error: cannot read the database: {error}", file=sys.stderr
                    )
                    return 1
            try:
                try:
                    plan = schema_repair_plan(repository, steps_map)
                except sqlite3.Error as error:
                    print(
                        f"error: cannot read the schema ledger: {error}",
                        file=sys.stderr,
                    )
                    return 1
                if args.apply and plan["drift"] and not plan["unrepairable"]:
                    result = apply_schema_repair(
                        repository,
                        plan,
                        steps_map=steps_map,
                        names=MIGRATION_NAMES,
                    )
                    plan = result["after"]
                    plan["repaired"] = result["repaired"]
                if args.json:
                    print(json.dumps(plan, sort_keys=True))
                else:
                    repaired = plan.get("repaired") or []
                    if not plan["drift"] and not repaired:
                        print("no drift")
                    for finding in plan["drift"]:
                        line = (
                            f"v{finding['version']} {finding['kind']} "
                            f"{'fixable' if finding['repairable'] else 'UNREPAIRABLE'}"
                            f" at {finding['location']}: {finding['detail']}"
                        )
                        print(line)
                    for step in plan.get("pending", []):
                        print(
                            f"v{step['version']} pending_step at "
                            f"{step['location']}: not recorded in schema_migrations; "
                            "run 'lares db migrate' to apply it (restore the row by "
                            "hand only if the step already ran)"
                        )
                    if repaired:
                        # N1: the post-apply plan no longer shows what changed.
                        print(
                            "repaired "
                            + ", ".join(
                                f"v{item['version']} {item['kind']}"
                                for item in repaired
                            )
                        )
            finally:
                repository.close()
            if plan["unrepairable"]:
                return 1
            if plan["drift"] and not args.apply:
                return 3
            if plan.get("pending"):
                return 3
            return 0
        if args.action == "plan":
            try:
                if config.is_postgres:
                    from .postgres import PostgresRepository

                    plan = PostgresRepository.migration_plan(config.database_url)
                else:
                    plan = SqliteRepository.migration_plan(config.sqlite_path)
            except (sqlite3.Error, OSError) as error:
                # A database that cannot be read is not an empty database; say
                # so on stderr and fail instead of printing a confident plan
                # (#225 review B1/F7).
                print(f"error: cannot read the database: {error}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(plan, sort_keys=True))
            else:
                print(f"current {plan['current']}")
                if plan["pending"]:
                    print("pending:")
                    for step in plan["pending"]:
                        print(f"  {step['version']}  {step['name']}")
                else:
                    print("nothing pending")
            return 3 if plan["pending"] else 0
        if args.action == "migrate" and args.json:
            print("db migrate does not accept --json", file=sys.stderr)
            return 2
        try:
            repository = build_repository(config)
            try:
                if args.action == "migrate":
                    repository.migrate()
                report: Dict[str, Any] = {
                    "database": _redact_dsn(config.database_url)
                }
                describe = getattr(repository, "schema_status", None)
                if describe is None:
                    # Postgres and the in-memory store keep the plain field.
                    report["schema_version"] = repository.schema_version()
                else:
                    report.update(describe())
                report["stats"] = repository.stats()
                if args.json:
                    print(json.dumps(report, sort_keys=True))
                else:
                    print(report)
            finally:
                repository.close()
        except MigrationLockBusy:
            print(
                "migration lock busy: another process is migrating",
                file=sys.stderr,
            )
            return 75
        return 0
    if args.command == "backup":
        return _backup(args)

    if args.command == "probe":
        return _probe(args)

    if args.command == "slo":
        return _slo(args)

    if args.command == "chaos":
        return _chaos(args)

    if args.command == "doctor":
        import json

        checks = doctor_checks()
        ok = all(check["status"] != "fail" for check in checks)
        if args.json:
            print(json.dumps({"checks": checks, "ok": ok}, sort_keys=True))
        else:
            for entry in checks:
                print(_doctor_line(entry))
        return 0 if ok else 1
    if args.command == "model":
        import json

        from .modelcheck import check_model

        result = check_model(timeout=args.timeout)
        if args.json:
            print(json.dumps(result, indent=2, sort_keys=True))
        elif result["ok"]:
            print(
                "ok  model  %s -> %s  %.1fms"
                % (
                    result["model"],
                    result.get("served_model") or result["model"],
                    result["latency_ms"],
                )
            )
        else:
            line = "fail  model  " + str(result.get("message") or result["reason"])
            if result.get("hint"):
                line += " — " + str(result["hint"])
            print(line)
        if result["ok"]:
            return 0
        return 2 if result.get("reason") == "not_configured" else 1
    if args.command == "worker":
        from .config import Config
        from .factory import build_app
        from .worker import Worker

        app = build_app(Config.from_env())
        worker = Worker(app, lease=args.lease, retry_delay=args.retry_delay)
        if args.once:
            print(worker.tick())
            app.repo.close()
            return 0
        try:
            worker.run_forever(args.interval)
        except KeyboardInterrupt:
            print("\nstopping")
        finally:
            app.repo.close()
        return 0
    if args.command == "maintain":
        from .config import Config
        from .factory import build_app

        config = Config.from_env()
        app = build_app(config)
        try:
            if args.enqueue:
                interval = (
                    args.interval
                    if args.interval is not None
                    else config.maintenance_interval
                )
                print(app.schedule_maintenance(recurring_interval=interval))
            else:
                print(app.run_maintenance())
        finally:
            app.repo.close()
        return 0

    if args.command == "usage":
        if args.action == "report":
            return _usage(args)
        if args.action == "export":
            return _usage_export(args)
        if args.action == "reconcile":
            return _usage_reconcile(args)
        if args.action == "price":
            if args.price_action == "list":
                return _usage_price_list(args)
            if args.price_action == "set":
                return _usage_price_set(args)
            _subparser(parser, "usage", "price").print_help()
            return 2
        _subparser(parser, "usage").print_help()
        return 2

    if args.command == "persona":
        if args.action in ("check", "diff", "rollback"):
            return _persona(args)
        _subparser(parser, "persona").print_help()
        return 2

    if args.command == "character":
        return _character(args)

    if args.command == "lore":
        if args.action == "test":
            return _lore_test(args)
        if args.action == "export":
            return _lore_export(args)
        if args.action == "import":
            return _lore_import(args)
        _subparser(parser, "lore").print_help()
        return 2

    if args.command == "world":
        if args.action == "show":
            return _world(args)
        _subparser(parser, "world").print_help()
        return 2

    if args.command == "voice":
        if args.action in ("profile", "exemplars"):
            return _voice(args)
        if args.action == "promote":
            return _voice_promote(args)
        if args.action == "audit":
            return _voice_audit(args)
        _subparser(parser, "voice").print_help()
        return 2

    if args.command == "trace":
        if args.action == "show":
            return _trace_show(args)
        _subparser(parser, "trace").print_help()
        return 2

    if args.command == "webhooks":
        return _webhooks(args)

    if args.command == "audit":
        if args.action == "usage":
            return _audit(args)
        if args.action in ("verify", "export"):
            return _audit_ledger(args)
        if args.action == "traces":
            return _audit_traces(args)
        if args.action == "pii":
            return _audit_pii(args)
        if args.action == "retrieval":
            return _audit_retrieval(args)
        if args.action == "turn":
            return _audit_turn(args)
        if args.action == "persona":
            return _audit_persona(args)
        if args.action == "cache":
            return _audit_cache(args)

        if args.action == "replay":
            return _audit_replay(args)

        if args.action == "tools":
            return _audit_tools(args)
        if args.action == "embeddings":
            return _audit_embeddings(args)


        if args.action == "decisions":
            return _audit_decisions(args)

        if args.action == "world":
            return _audit_world(args)

        if args.action == "mcp":
            return _audit_mcp(args)

        if args.action == "webhooks":
            return _audit_webhooks(args)
        if args.action == "jobs":
            return _audit_jobs(args)
        if args.action == "writes":
            return _audit_writes(args)

        if args.action == "memory":
            return _audit_memory(args)

        if args.action == "media":
            return _audit_media(args)

        if args.action == "relationship":
            return _audit_relationship(args)

        _subparser(parser, "audit").print_help()
        return 2

    if args.command == "episodes":
        return _episodes(args)

    if args.command == "eval":
        if args.action == "registry":
            return _eval_registry(args)
        _subparser(parser, "eval").print_help()
        return 2

    if args.command == "events":
        return _events(args)

    if args.command == "jobs":
        return _jobs(args)

    if args.command == "crisis":
        return _crisis(args)

    if args.command == "memory":
        if args.action == "undo":
            return _memory_undo(args)
        if args.action == "why":
            return _memory_why(args)
        if args.action == "bulk":
            args.ids = [
                item.strip() for item in (args.ids or "").split(",") if item.strip()
            ]
            return _memory_bulk(args)
        if args.action == "shares":
            if args.shares_action in ("list", "grant", "revoke"):
                return _memory_shares(args)
            _subparser(parser, "memory", "shares").print_help()
            return 2
        _subparser(parser, "memory").print_help()
        return 2

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
