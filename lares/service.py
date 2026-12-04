"""Application service.

The service owns the use cases. Storage, the model, the clock, and the policy are
injected, so the same code runs against the in-memory repository in tests, the
SQLite repository locally, and a future Postgres adapter in production.

The chat path (screen, retrieve, generate, stream) and the agent path (memory
extraction, reconciliation, relationship updates) are split: with
``async_extraction`` enabled, writes happen on a background worker so the reply
latency never depends on them.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from . import __version__, dsar
from .auth import (
    ROLES,
    ControlTokenExpired,
    authenticate,
    current_principal,
    current_tenant,
    require_role,
    reset_principal,
    set_principal,
    sign_control,
    sign_session,
    verify_control,
)
from .controls import (
    FORGET_TOPIC_MAX_CANDIDATES,
    FORGET_TOPIC_POLICY,
    FORGET_TOPIC_POLICY_VERSION,
    FORGET_TOPIC_THRESHOLD,
    MAX_PATTERN_LENGTH,
    MAX_PATTERN_TOKENS,
    PATTERN_POLICY,
    PATTERN_POLICY_VERSION,
    UNDO_POLICY,
    UNDO_POLICY_VERSION,
    UNDO_WINDOW_SECONDS,
    match_topic,
    normalize_pattern,
    pattern_matches,
    pattern_tokens,
    pattern_warning,
    restore_tombstone,
    soft_delete,
)
from .embeddings import EmbeddingProvider, build_provider
from .errors import ApiError, Conflict, Forbidden, LaresError
from .extract import extract_memories
from .grounding import ground_reply
from .inbox import (
    MAX_INBOX_BODY,
    MAX_INBOX_ITEMS,
    MAX_INBOX_MEMORY_IDS,
    MAX_INBOX_TITLE,
    MAX_SNOOZE_SECONDS,
    default_copy,
)
from .inbox import (
    decision_id as inbox_decision_id,
)
from .inbox import (
    input_hash as inbox_input_hash,
)
from .inbox import (
    public_item as public_inbox_item,
)
from .llm import DEFAULT_MAX_HISTORY_CHARS, DeterministicGateway, ModelGateway
from .maintenance import (
    enqueue_maintenance as enqueue_maintenance_job,
)
from .maintenance import (
    run_maintenance as run_maintenance_pass,
)
from .memory import (
    DEFAULT_HALF_LIFE,
    SCOPES,
    WritePlan,
    fork,
    memory_scope,
    memory_scope_id,
    new_memory,
    plan_writes,
    retrieve_with_candidates,
    rollback,
)
from .memory import (
    score as memory_score,
)
from .observability import Metrics
from .pagination import paginate
from .payments import handle_stripe_event, verify_stripe_signature
from .persona import PersonaSpec, score_reply
from .proactive import Candidate
from .proactive import select as select_proactive
from .proactive import utility as candidate_utility
from .repository import InMemoryRepository, Repository
from .runtime import LarState, interact
from .safety import Policy, screen
from .tracing import (
    capture_trace,
    current_collector,
    current_trace_id,
    start_turn_trace,
)
from .usage import usage_context
from .validation import (
    MAX_DESCRIPTION,
    MAX_NAME,
    MAX_PROMPT,
    MAX_REASON,
    MAX_TEXT,
    MAX_USER_ID,
    ensure_allowed,
    optional_str,
    require_int,
    require_number,
    require_str,
    validate_canon,
    validate_card,
)

SUPPORT_REPLY = (
    "I'm really sorry you're feeling this way. I'm not able to help with this "
    "the way a person can. Please reach out to a local crisis line or someone "
    "you trust right now. If you are in immediate danger, contact emergency "
    "services."
)

MAX_BULK_MEMORIES = 200
BULK_PREVIEW_SAMPLES = 20
BULK_PREVIEW_DIFFS = 50
BULK_CONFIRM_TTL = 300
BULK_PATCH_FIELDS = ("text", "importance", "pinned")
FORGET_TOPIC_PREVIEW_SAMPLES = 50
FORGET_TOPIC_CONFIRM_TTL = 300
MAX_FORGET_TOPIC_LENGTH = 200
MAX_UNDO_TOKEN_LENGTH = 200
MAX_DO_NOT_REMEMBER = 200

POLICY_FALLBACK_REPLY = (
    "I'd rather not go there. Let's talk about something else — "
    "how has your day been?"
)

STREAM_ERROR_REPLY = "I lost my thread for a moment. Say that again?"

# Embedding calls are an enhancement: after repeated provider failures the
# service opens a short circuit and falls back to keyword retrieval instead of
# paying the timeout on every turn.
EMBEDDING_FAILURE_THRESHOLD = 3
EMBEDDING_COOLDOWN = 60.0

PLANS: Dict[str, float] = {"free": 0.0, "plus": 9.99, "pro": 19.99}

# Prometheus label values must not carry user or tenant ids: the raw request
# path yields one series per id (unbounded cardinality) and hands the id to any
# scraper. This table mirrors the paths the HTTP handler serves on path parts:
# the `App.dispatch` routes plus `/metrics` and `/v1/webhooks/{provider}`, which
# `server.py` answers before dispatch. Keep it in sync with both. A braced
# segment is a parameter, everything else is literal; unknown paths collapse to
# a single bounded ``unmatched`` value.
ROUTE_TEMPLATES: Tuple[Tuple[str, ...], ...] = (
    ("health",),
    ("ready",),
    ("metrics",),
    ("openapi.json",),
    ("v1", "auth", "session"),
    ("v1", "auth", "me"),
    ("v1", "admin", "stats"),
    ("v1", "characters"),
    ("v1", "characters", "{character_id}"),
    ("v1", "characters", "{character_id}", "memories"),
    ("v1", "conversations"),
    ("v1", "conversations", "{conversation_id}"),
    ("v1", "conversations", "{conversation_id}", "messages"),
    ("v1", "conversations", "{conversation_id}", "regenerate"),
    ("v1", "conversations", "{conversation_id}", "branch"),
    ("v1", "conversations", "{conversation_id}", "rollback"),
    ("v1", "memories", "{memory_id}"),
    ("v1", "memories", "{memory_id}", "pin"),
    ("v1", "memories", "{memory_id}", "unpin"),
    ("v1", "memories", "bulk"),
    ("v1", "memories", "bulk", "preview"),
    ("v1", "memories", "forget-topic"),
    ("v1", "memories", "forget-topic", "preview"),
    ("v1", "memories", "undo"),
    ("v1", "memories", "do-not-remember"),
    ("v1", "memories", "do-not-remember", "{pattern_id}"),
    ("v1", "dsar", "{user_id}", "export"),
    ("v1", "dsar", "{user_id}", "erase"),
    ("v1", "maintenance", "run"),
    ("v1", "maintenance", "schedule"),
    ("v1", "relationships", "{user_id}"),
    ("v1", "proactive"),
    ("v1", "proactive", "decide"),
    ("v1", "inbox"),
    ("v1", "inbox", "{item_id}"),
    ("v1", "inbox", "{item_id}", "read"),
    ("v1", "inbox", "{item_id}", "dismiss"),
    ("v1", "inbox", "{item_id}", "snooze"),
    ("v1", "inbox", "{item_id}", "convert"),
    ("v1", "events"),
    ("v1", "billing", "subscribe"),
    ("v1", "billing", "coins"),
    ("v1", "billing", "subscription", "{user_id}"),
    ("v1", "moderation", "report"),
    ("v1", "moderation", "block"),
    ("v1", "moderation", "logs"),
    ("v1", "turns", "{turn_id}", "trace"),
    ("v1", "turns", "{turn_id}", "retrieval"),
    ("v1", "webhooks", "{provider}"),
)


def route_template(path: str) -> str:
    """Return the bounded metrics label for ``path``.

    The result is the matching route template (``/v1/dsar/{user_id}/export``)
    or the fixed ``unmatched`` when no route takes that shape. Empty segments
    are dropped, matching how ``App.dispatch`` splits a path.
    """
    parts = tuple(part for part in urlparse(path).path.split("/") if part)
    for template in ROUTE_TEMPLATES:
        if len(parts) != len(template):
            continue
        if all(
            (expected.startswith("{") and expected.endswith("}"))
            or expected == actual
            for expected, actual in zip(template, parts)
        ):
            return "/" + "/".join(template)
    return "unmatched"



@dataclass
class ExtractionRecord:
    """A queued extraction job: everything the agent path needs to write."""

    conversation_id: str
    character_id: str
    user_id: str
    branch_id: str
    turn: int
    text: str
    source_id: str
    trace_id: Optional[str] = None
    tenant_id: Optional[str] = None


@dataclass
class StreamHandle:
    """A streaming reply: meta first, then chunk/done/error frames."""

    meta: Dict[str, Any]
    events: Iterator[Dict[str, Any]]
    payload: Dict[str, Any] = field(default_factory=dict)


class App:
    """Repository-backed Lares service."""

    def __init__(
        self,
        *,
        token: Optional[str] = None,
        auth_secret: Optional[str] = None,
        stripe_webhook_secret: Optional[str] = None,
        webhook_tolerance: int = 300,
        oidc_verifier: Optional[Any] = None,
        policy: Optional[Policy] = None,
        repository: Optional[Repository] = None,
        gateway: Optional[ModelGateway] = None,
        clock: Optional[Any] = None,
        async_extraction: bool = False,
        history_max_chars: int = DEFAULT_MAX_HISTORY_CHARS,
        consolidation_min_age_days: float = 14.0,
        retention_days: float = 90.0,
        embedding_provider: Optional[EmbeddingProvider] = None,
        metrics: Optional[Metrics] = None,
        trace_enabled: bool = True,
    ) -> None:
        self.token = token
        self.auth_secret = auth_secret
        # Bulk/undo confirmations are signed even when the deployment runs
        # without auth (local dev): an unauthenticated operator must not be able
        # to forge a "confirmed" bulk delete by editing the request body.
        self._control_secret = auth_secret or uuid.uuid4().hex
        self.stripe_webhook_secret = stripe_webhook_secret
        self.webhook_tolerance = max(0, int(webhook_tolerance))
        self.oidc_verifier = oidc_verifier
        self.policy = policy or Policy()
        self.repo: Repository = repository or InMemoryRepository()
        self.gateway: ModelGateway = gateway or DeterministicGateway()
        self._clock = clock or time.time
        self.async_extraction = bool(async_extraction)
        self.history_max_chars = max(0, int(history_max_chars))
        self.consolidation_min_age_days = max(0.0, float(consolidation_min_age_days))
        self.retention_days = max(0.0, float(retention_days))
        self.embedding_provider: EmbeddingProvider = (
            embedding_provider or build_provider()
        )
        self.metrics: Metrics = metrics or Metrics()
        self.trace_enabled = bool(trace_enabled)
        self._embed_lock = threading.Lock()
        self._embed_failures = 0
        self._embed_open_until = 0.0
        attach = getattr(self.gateway, "attach_metrics", None)
        if attach is not None:
            attach(self.metrics)

        self._extraction_queue: "queue.Queue[ExtractionRecord]" = queue.Queue()
        self._extraction_cond = threading.Condition()
        self._extraction_pending = 0
        self._extraction_thread: Optional[threading.Thread] = None
        self._extraction_stop = False

    def now(self) -> float:
        return float(self._clock())

    def _engine_name(self) -> str:
        name = getattr(self.gateway, "name", None)
        if name:
            return str(name)
        return type(self.gateway).__name__

    @staticmethod
    def _query_int(query: Dict[str, List[str]], key: str, default: int) -> int:
        raw = query.get(key, [str(default)])[0]
        try:
            return int(raw)
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", f"{key} must be an integer")

    # ------------------------------------------------------------ chat helpers
    def _history(
        self,
        conversation_id: str,
        *,
        before_index: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        messages = self.repo.list_messages(conversation_id)
        if before_index is not None:
            messages = messages[:before_index]
        return [
            {"role": message["role"], "text": message["text"]}
            for message in messages
            if message["role"] in ("user", "assistant")
        ]

    # ------------------------------------------------------------- embeddings
    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed via the provider; never let provider failure break a path."""

        now = self.now()
        with self._embed_lock:
            if now < self._embed_open_until:
                return []
        try:
            vectors = self.embedding_provider.embed(texts)
        except Exception:
            self._record_embed_failure(now)
            return []
        if len(vectors) != len(texts):
            self._record_embed_failure(now)
            return []
        with self._embed_lock:
            self._embed_failures = 0
            self._embed_open_until = 0.0
        return [list(vector) for vector in vectors]

    def _record_embed_failure(self, now: float) -> None:
        self.metrics.inc("lares_embedding_failures_total")
        with self._embed_lock:
            self._embed_failures += 1
            if self._embed_failures >= EMBEDDING_FAILURE_THRESHOLD:
                self._embed_failures = 0
                self._embed_open_until = now + EMBEDDING_COOLDOWN

    def _embed_query(self, text: str) -> Optional[List[float]]:
        vectors = self._embed_texts([text])
        return vectors[0] if vectors else None

    def _embed_and_store(self, memories: List[Any]) -> None:
        if not memories:
            return
        try:
            vectors = self._embed_texts([memory.text for memory in memories])
            for memory, vector in zip(memories, vectors):
                self.repo.save_embedding(
                    memory.id, self.embedding_provider.name, vector
                )
        except Exception:
            # Vectors are an enhancement; the relic itself is already durable.
            return

    def _copy_embeddings(self, clones: List[Any]) -> None:
        """Replicate fork source vectors onto the cloned relic ids."""

        if not clones:
            return
        try:
            parents = [clone.parent_id for clone in clones if clone.parent_id]
            source_vectors = self.repo.get_embeddings(parents) if parents else {}
            for clone in clones:
                vector = source_vectors.get(clone.parent_id or "")
                if vector:
                    self.repo.save_embedding(
                        clone.id, self.embedding_provider.name, vector
                    )
        except Exception:
            return

    def _retrieve_memories(
        self,
        character_id: str,
        branch: str,
        text: str,
        now: float,
        *,
        k: int = 4,
        max_chars: int = 800,
    ) -> List[Any]:
        """Retrieve with the hybrid keyword + vector score."""

        used, _ = self._retrieve_memories_with_candidates(
            character_id, branch, text, now, k=k, max_chars=max_chars
        )
        return used

    def _retrieve_memories_with_candidates(
        self,
        character_id: str,
        branch: str,
        text: str,
        now: float,
        *,
        k: int = 4,
        max_chars: int = 800,
    ) -> Tuple[List[Any], List[Dict[str, Any]]]:
        """Retrieve and keep the ranked candidates for citations/audit."""

        collector = current_collector()
        span_context = (
            collector.span("memory.retrieve", {"k": k, "max_chars": max_chars})
            if collector is not None
            else contextlib.nullcontext()
        )
        with span_context as span:
            pool = self.repo.list_memories(character_id, branch)
            query_embedding = self._embed_query(text)
            embeddings: Dict[str, List[float]] = {}
            if query_embedding:
                embeddings = self.repo.get_embeddings(
                    [memory.id for memory in pool]
                )
            used, candidates = retrieve_with_candidates(
                pool,
                text,
                now,
                k=k,
                max_chars=max_chars,
                branch=branch,
                query_embedding=query_embedding,
                embeddings=embeddings,
            )
            for memory in used:
                self.repo.save_memory(memory)
            self._record_retrieval(
                text,
                candidates,
                candidate_count=len(pool),
                dense=bool(query_embedding),
            )
            if span is not None:
                span["attributes"].update(
                    {
                        "candidate_count": len(pool),
                        "selected_count": len(used),
                        "selected_chars": sum(len(memory.text) for memory in used),
                        "dense": bool(query_embedding),
                        "relic_ids": [memory.id for memory in used],
                        "scores": [
                            round(
                                memory_score(
                                    memory,
                                    text,
                                    now,
                                    query_embedding=query_embedding,
                                    embeddings=embeddings,
                                ),
                                6,
                            )
                            for memory in used
                        ],
                    }
                )
        return used, candidates

    def _record_retrieval(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        *,
        candidate_count: int,
        dense: bool,
    ) -> None:
        """Persist the bounded inspection snapshot for the active turn.

        The snapshot is evidence for citations, so a write failure is counted
        but never allowed to fail the chat turn. When there is no active turn
        collector (CLI retrieval, benchmarks) there is nothing to attach it to.
        """

        collector = current_collector()
        if collector is None or not collector.turn_id:
            return
        save = getattr(self.repo, "save_turn_retrieval", None)
        if save is None:
            return
        now = float(collector.created_at or self.now())
        record = {
            "turn_id": collector.turn_id,
            "tenant_id": collector.tenant_id or current_tenant(),
            "user_id": collector.user_id,
            "conversation_id": collector.conversation_id,
            "turn": int(collector.turn or 0),
            "query_hash": hashlib.sha256(
                (query or "").encode("utf-8")
            ).hexdigest(),
            "candidate_count": max(0, int(candidate_count)),
            "selected_count": sum(
                1 for candidate in candidates if candidate.get("selected")
            ),
            "truncated": int(candidate_count) > len(candidates),
            "dense": bool(dense),
            "candidates": candidates,
            "created_at": now,
            "updated_at": now,
        }
        try:
            save(record)
        except Exception:
            self.metrics.inc(
                "lares_retrieval_dropped_total", labels={"reason": "write_failed"}
            )

    def _screen_reply(self, reply: str) -> Tuple[str, Dict[str, Any]]:
        """Enforce the output-side policy. Returns (delivered_text, verdict)."""

        verdict = screen(reply, self.policy)
        if verdict["action"] == "block":
            return POLICY_FALLBACK_REPLY, verdict
        if verdict["action"] == "support":
            return SUPPORT_REPLY, verdict
        return reply, verdict

    # --------------------------------------------------------------- extraction
    def _extraction_record(
        self, context: Dict[str, Any], turn: int
    ) -> ExtractionRecord:
        return ExtractionRecord(
            conversation_id=context["conversation"]["id"],
            character_id=context["character"]["id"],
            user_id=context["user_id"],
            branch_id=context["branch"],
            turn=turn,
            text=context["text"],
            source_id=context["user_message"]["id"],
            trace_id=current_trace_id(),
            tenant_id=current_tenant(),
        )

    def _plan_extraction(self, record: ExtractionRecord) -> WritePlan:
        """Plan the write pipeline without applying it.

        Do-not-remember rules are admission control, so they are applied to the
        extracted candidates **before** reconciliation: a blocked candidate can
        neither be written nor supersede an existing preference. Rejected rows
        keep a hash and the rule id, never the candidate text.
        """

        candidates = extract_memories(record.text)
        patterns = self._patterns_for_user(record.user_id)
        kept: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        for candidate in candidates:
            text = str(candidate.get("text") or "")
            hit = next(
                (
                    rule
                    for rule in patterns
                    if pattern_matches(rule["pattern"], text)
                ),
                None,
            )
            if hit is None:
                kept.append(candidate)
            else:
                rejected.append(
                    {
                        "reason": "do_not_remember",
                        "pattern_id": hit["id"],
                        "text_hash": hashlib.sha256(
                            text.encode("utf-8")
                        ).hexdigest(),
                    }
                )
        plan = plan_writes(
            self.repo.list_memories(record.character_id, record.branch_id),
            kept,
            branch_id=record.branch_id,
            source_turn=record.turn,
            source_id=record.source_id,
            created_at=self.now(),
            meta={
                "character_id": record.character_id,
                "user_id": record.user_id,
            },
        )
        plan.skipped.extend(rejected)
        return plan

    def _patterns_for_user(self, user_id: str) -> List[Dict[str, Any]]:
        list_patterns = getattr(self.repo, "list_memory_patterns", None)
        if list_patterns is None:
            return []
        try:
            rows = list_patterns(
                tenant_id=current_tenant(),
                user_id=str(user_id),
                limit=MAX_DO_NOT_REMEMBER,
            )
        except Exception:  # pragma: no cover - defensive adapter failure
            return []
        return [row for row in rows if isinstance(row, dict)]

    def _apply_plan(
        self, plan: WritePlan, record: ExtractionRecord
    ) -> Dict[str, Any]:
        collector = current_collector()
        span_context = (
            collector.span("memory.write", {"turn": record.turn})
            if collector is not None
            else contextlib.nullcontext()
        )
        with span_context as span:
            for memory in plan.refreshed + plan.superseded + plan.writes:
                self.repo.save_memory(memory)
            self._embed_and_store(plan.writes)

            if plan.writes:
                self._append_event(
                    "memory.written",
                    {
                        "user_id": record.user_id,
                        "ids": [memory.id for memory in plan.writes],
                        "turn": record.turn,
                    },
                    session_id=record.conversation_id,
                )
            if plan.superseded:
                self._append_event(
                    "memory.superseded",
                    {
                        "user_id": record.user_id,
                        "ids": [memory.id for memory in plan.superseded],
                        "reason": "contradiction",
                    },
                    session_id=record.conversation_id,
                )

            rejected = [
                row
                for row in plan.skipped
                if row.get("reason") == "do_not_remember"
            ]
            if rejected:
                self.metrics.inc(
                    "lares_memory_rejected_total",
                    labels={"reason": "do_not_remember"},
                )
                self._append_event(
                    "memory.rejected",
                    {
                        "user_id": record.user_id,
                        "reason": "do_not_remember",
                        "count": len(rejected),
                        "pattern_ids": sorted(
                            {
                                str(row.get("pattern_id"))
                                for row in rejected
                                if row.get("pattern_id")
                            }
                        ),
                        "text_hashes": [
                            str(row.get("text_hash"))
                            for row in rejected
                            if row.get("text_hash")
                        ],
                    },
                    session_id=record.conversation_id,
                )

            summary = {
                "written": len(plan.writes),
                "skipped": len(plan.skipped) - len(rejected),
                "superseded": len(plan.superseded),
                "rejected": len(rejected),
            }
            if plan.writes or plan.skipped or plan.superseded:
                self._append_event(
                    "extraction.applied",
                    dict(summary, turn=record.turn),
                    session_id=record.conversation_id,
                )
            if span is not None:
                span["attributes"].update(
                    {
                        "written": summary["written"],
                        "skipped": summary["skipped"],
                        "superseded": summary["superseded"],
                        "relic_ids": [
                            memory.id for memory in plan.writes
                        ],
                    }
                )
            return summary

    def _apply_extraction(self, record: ExtractionRecord) -> Dict[str, Any]:
        """Run the agent-path write pipeline for one settled turn.

        A synchronous extraction is a child of the live ``chat.turn`` span. An
        async one runs after the HTTP span ended, so it starts a linked
        collector with the recorded trace id and merges its spans into the
        turn's stored row.
        """

        collector = current_collector()
        if collector is not None:
            with collector.span("extract.run", {"turn": record.turn}):
                return self._apply_plan(self._plan_extraction(record), record)
        if not record.trace_id or not self.trace_enabled:
            return self._apply_plan(self._plan_extraction(record), record)
        linked = start_turn_trace(
            self.repo,
            conversation_id=record.conversation_id,
            turn=record.turn,
            tenant_id=record.tenant_id or current_tenant(),
            user_id=record.user_id,
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
            trace_id=record.trace_id,
            root_name="extract.run",
        )
        with capture_trace(linked):
            try:
                return self._apply_plan(self._plan_extraction(record), record)
            finally:
                self._finish_trace(linked)

    def _contradiction_extraction(
        self, context: Dict[str, Any], turn: int
    ) -> Optional[Dict[str, Any]]:
        """Pre-apply a contradiction flip so the reply sees the store's view.

        Non-contradiction turns keep the normal order (reply first, write
        after); only a plan that supersedes an active memory is applied before
        composition, so the reply never recites a claim already replaced.
        """

        if self.async_extraction:
            return None
        record = self._extraction_record(context, turn)
        plan = self._plan_extraction(record)
        if not plan.superseded:
            return None
        return self._apply_plan(plan, record)

    def apply_extraction_job(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        record = ExtractionRecord(
            conversation_id=str(payload["conversation_id"]),
            character_id=str(payload["character_id"]),
            user_id=str(payload.get("user_id") or "keeper"),
            branch_id=str(payload.get("branch_id") or "main"),
            turn=int(payload.get("turn", 0)),
            text=str(payload.get("text") or ""),
            source_id=str(payload.get("source_id") or ""),
            trace_id=str(payload.get("trace_id") or "") or None,
            tenant_id=str(payload.get("tenant_id") or "") or None,
        )
        return self._apply_extraction(record)

    def _queue_extraction(self, record: ExtractionRecord) -> None:
        with self._extraction_cond:
            self._extraction_pending += 1
        self._extraction_queue.put(record)
        if self._extraction_thread is None or not self._extraction_thread.is_alive():
            self._extraction_thread = threading.Thread(
                target=self._extraction_loop, daemon=True, name="lares-extraction"
            )
            self._extraction_stop = False
            self._extraction_thread.start()

    def _extraction_loop(self) -> None:
        while not self._extraction_stop:
            try:
                record = self._extraction_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._apply_extraction(record)
            except Exception:
                pass
            finally:
                self._extraction_queue.task_done()
                with self._extraction_cond:
                    self._extraction_pending -= 1
                    self._extraction_cond.notify_all()

    def drain_extraction(self, timeout: float = 5.0) -> bool:
        """Wait for queued extractions to finish. Returns True when drained."""

        with self._extraction_cond:
            self._extraction_cond.wait_for(
                lambda: self._extraction_pending == 0, timeout
            )
            return self._extraction_pending == 0

    def stop_extraction_worker(self, timeout: float = 5.0) -> None:
        self._extraction_stop = True
        thread = self._extraction_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._extraction_thread = None

    # -------------------------------------------------------------- characters
    def create_character(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = payload or {}
        card = payload.get("card")
        if card is not None:
            card = validate_card(card)
        else:
            card = {
                "name": require_str(payload, "name", max_length=MAX_NAME),
                "description": optional_str(
                    payload, "description", max_length=MAX_DESCRIPTION
                )
                or "",
                "personality": optional_str(
                    payload, "personality", max_length=MAX_PROMPT
                )
                or "",
                "system_prompt": optional_str(
                    payload, "system_prompt", max_length=MAX_PROMPT
                )
                or "",
                "first_mes": optional_str(payload, "greeting", max_length=MAX_TEXT)
                or "",
                "canon": validate_canon(payload.get("canon")),
            }

        spec = PersonaSpec.from_card(card)
        character = {
            "id": "lar_" + uuid.uuid4().hex[:12],
            "name": spec.name,
            "card": card,
            "created_at": self.now(),
            "tenant_id": current_tenant(),
        }
        self.repo.save_character(character)
        self.repo.save_state(LarState(lar_id=character["id"]))
        return self._character_summary(character)

    def list_characters(self) -> List[Dict[str, Any]]:
        return [
            self._character_summary(item)
            for item in self.repo.list_characters(tenant_id=current_tenant())
        ]

    def get_character(self, character_id: str) -> Dict[str, Any]:
        return self._character_summary(self._require_character(character_id))

    def _require_character(self, character_id: str) -> Dict[str, Any]:
        character = self.repo.get_character(
            character_id, tenant_id=current_tenant()
        )
        if character is None:
            raise ApiError(404, "not_found", "character not found")
        return character

    def _character_summary(self, character: Dict[str, Any]) -> Dict[str, Any]:
        spec = PersonaSpec.from_card(character["card"])
        return {
            "id": character["id"],
            "name": spec.name,
            "greeting": spec.greeting,
            "canon_count": len(spec.canon),
            "spec_issues": spec.validate(),
            "created_at": character["created_at"],
        }

    # ------------------------------------------------------------ conversations
    def create_conversation(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        character = self._require_character(str(payload.get("character_id") or ""))
        conversation = {
            "id": "conv_" + uuid.uuid4().hex[:12],
            "character_id": character["id"],
            "user_id": str(payload.get("user_id") or "keeper"),
            "branch_id": "main",
            "parent_id": None,
            "turn": 0,
            "created_at": self.now(),
            "tenant_id": current_tenant(),
        }
        self.repo.save_conversation(conversation)
        return self._conversation_summary(conversation)

    def list_conversations(self, character_id: Optional[str] = None) -> List[Dict[str, Any]]:
        return [
            self._conversation_summary(item)
            for item in self.repo.list_conversations(
                character_id, tenant_id=current_tenant()
            )
        ]

    def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        return self._conversation_summary(self._require_conversation(conversation_id))

    def get_turn_trace(self, turn_id: str) -> Dict[str, Any]:
        """Read one turn's local provenance, tenant-scoped.

        ``turnId`` is the composite ``<conversation_id>:<turn>`` the service
        has always used to identify a turn.
        """

        trace = self.repo.get_turn_trace(
            unquote(str(turn_id)), tenant_id=current_tenant()
        )
        if trace is None:
            raise ApiError(404, "not_found", "turn trace not found")
        conversation_id = trace.get("conversation_id")
        if conversation_id:
            self._require_conversation(str(conversation_id))
        return trace

    def get_turn_retrieval(self, turn_id: str) -> Dict[str, Any]:
        """Read the exact retrieval snapshot behind one turn (P16).

        The snapshot stores every ranked candidate with the score breakdown
        used for the turn. ``prompt_hash`` is joined from the turn trace so a
        reader can prove the reply was generated from this context without
        storing the prompt itself.
        """

        key = unquote(str(turn_id))
        retrieval = self.repo.get_turn_retrieval(
            key, tenant_id=current_tenant()
        )
        if retrieval is None:
            raise ApiError(404, "not_found", "turn retrieval not found")
        conversation_id = retrieval.get("conversation_id")
        if conversation_id:
            self._require_conversation(str(conversation_id))
        trace = self.repo.get_turn_trace(key, tenant_id=current_tenant())
        result = dict(retrieval)
        result["prompt_hash"] = (trace or {}).get("prompt_hash")
        result["trace_id"] = (trace or {}).get("trace_id")
        result["reply"] = None
        result["citations"] = []
        result["grounding"] = None
        turn_number: Optional[int] = None
        if ":" in key:
            try:
                turn_number = int(key.rsplit(":", 1)[1])
            except ValueError:
                turn_number = None
        if conversation_id and turn_number is not None:
            for message in self.repo.list_messages(str(conversation_id)):
                if (
                    message.get("role") == "assistant"
                    and int(message.get("turn") or -1) == turn_number
                ):
                    meta = message.get("meta") or {}
                    result["reply"] = message.get("text")
                    result["citations"] = meta.get("citations") or []
                    result["grounding"] = meta.get("grounding")
                    break
            if result["grounding"] is None and result["reply"]:
                # Slice-1 snapshots predate stored attribution; recompute the
                # deterministic decision from the same candidates.
                grounded = ground_reply(
                    str(result["reply"]), retrieval.get("candidates") or []
                )
                result["citations"] = grounded["citations"]
                result["grounding"] = grounded["grounding"]
        return result

    def _require_conversation(self, conversation_id: str) -> Dict[str, Any]:
        conversation = self.repo.get_conversation(
            conversation_id, tenant_id=current_tenant()
        )
        if conversation is None:
            raise ApiError(404, "not_found", "conversation not found")
        return conversation

    def _conversation_summary(self, conversation: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "id": conversation["id"],
            "character_id": conversation["character_id"],
            "user_id": conversation["user_id"],
            "branch_id": conversation["branch_id"],
            "parent_id": conversation.get("parent_id"),
            "turn": int(conversation["turn"]),
            "message_count": len(self.repo.list_messages(conversation["id"])),
            "created_at": conversation["created_at"],
        }

    def list_messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        self._require_conversation(conversation_id)
        return self.repo.list_messages(conversation_id)

    def branch_conversation(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        parent = self._require_conversation(conversation_id)
        child = {
            "id": "conv_" + uuid.uuid4().hex[:12],
            "character_id": parent["character_id"],
            "user_id": parent["user_id"],
            "branch_id": "branch_" + uuid.uuid4().hex[:12],
            "parent_id": conversation_id,
            "turn": int(parent["turn"]),
            "created_at": self.now(),
            "tenant_id": parent.get("tenant_id", current_tenant()),
        }
        self.repo.save_conversation(child)

        copied = []
        for message in self.repo.list_messages(conversation_id):
            copied.append(
                {
                    "id": "msg_" + uuid.uuid4().hex[:12],
                    "conversation_id": child["id"],
                    "role": message["role"],
                    "text": message["text"],
                    "turn": int(message["turn"]),
                    "sequence": int(message.get("sequence", 0)),
                    "engine": message.get("engine"),
                    "created_at": message["created_at"],
                    "meta": dict(message.get("meta") or {}, copied_from=message["id"]),
                }
            )
        self.repo.replace_messages(child["id"], copied)

        source = self.repo.list_memories(parent["character_id"], parent["branch_id"])
        clones = fork(source, parent["branch_id"], child["branch_id"])
        for clone in clones:
            self.repo.save_memory(clone)
        self._copy_embeddings(clones)

        self._append_event(
            "conversation.branched",
            {"parent_id": conversation_id, "child_id": child["id"]},
            session_id=child["id"],
        )
        return self._conversation_summary(child)

    def rollback_conversation(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        conversation = self._require_conversation(conversation_id)
        to_turn = require_int(
            payload,
            "to_turn",
            minimum=0,
            maximum=int(conversation["turn"]),
            default=0,
        )

        source = self.repo.list_memories(
            conversation["character_id"], conversation["branch_id"]
        )
        changed = rollback(source, conversation["branch_id"], to_turn)
        for memory in changed:
            self.repo.save_memory(memory)

        messages = [
            message
            for message in self.repo.list_messages(conversation_id)
            if int(message.get("turn", 0)) <= to_turn
        ]
        self.repo.replace_messages(conversation_id, messages)
        conversation["turn"] = to_turn
        self.repo.save_conversation(conversation)

        self._append_event(
            "conversation.rolled_back",
            {"to_turn": to_turn, "tombstoned": len(changed)},
            session_id=conversation_id,
        )
        return {
            "rolled_back": [memory.to_dict() for memory in changed],
            "conversation": self._conversation_summary(conversation),
        }

    # ------------------------------------------------------------------ messages
    def _chat_prelude(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        now: float,
    ) -> Dict[str, Any]:
        """Shared chat-path prelude: validate, screen, persist the user turn."""

        conversation = self._require_conversation(conversation_id)
        character = self._require_character(conversation["character_id"])
        spec = PersonaSpec.from_card(character["card"])

        text = require_str(payload, "text", max_length=MAX_TEXT)

        verdict = screen(text, self.policy)
        if verdict["action"] == "block":
            self.repo.append_moderation(
                {
                    "content_type": "message",
                    "content_id": None,
                    "action": "block",
                    "labels": verdict["labels"],
                    "reporter_id": conversation["user_id"],
                    "reason": "policy",
                }
            )
            raise ApiError(
                403,
                "policy_blocked",
                "message blocked by policy",
                {"labels": verdict["labels"]},
            )

        history = self._history(conversation_id)

        conversation["turn"] = int(conversation["turn"]) + 1
        self.repo.save_conversation(conversation)
        turn = int(conversation["turn"])
        branch = conversation["branch_id"]
        user_id = conversation["user_id"]

        user_message = self._append_message(conversation_id, "user", text, turn)
        self._append_event(
            "message.user", {"turn": turn, "text": text}, session_id=conversation_id
        )

        return {
            "conversation": conversation,
            "character": character,
            "spec": spec,
            "text": text,
            "verdict": verdict,
            "history": history,
            "turn": turn,
            "branch": branch,
            "user_id": user_id,
            "user_message": user_message,
        }

    # --------------------------------------------------------------- provenance
    def _start_trace(self, context: Dict[str, Any]) -> Any:
        return start_turn_trace(
            self.repo,
            conversation_id=context["conversation"]["id"],
            turn=context["turn"],
            tenant_id=current_tenant(),
            user_id=context.get("user_id"),
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
        )

    def _finish_trace(self, trace: Any) -> None:
        """Attach the ledger summary and persist the turn trace.

        Tracing never breaks a turn: a collector failure is counted and the
        request's result is returned unchanged.
        """

        if trace is None:
            return
        try:
            rows = self.repo.list_usage_records(
                conversation_id=trace.conversation_id,
                since=max(0.0, float(trace.created_at) - 5.0),
                limit=200,
            )
            rows = [
                row for row in rows if str(row.get("turn_id")) == str(trace.turn)
            ]
            if rows:
                currencies = sorted(
                    {str(row.get("currency") or "usd") for row in rows}
                )
                trace.set(
                    {
                        "cost_micros": sum(
                            int(row.get("cost_micros") or 0) for row in rows
                        ),
                        "currency": currencies[0] if len(currencies) == 1 else "mixed",
                        "models": sorted(
                            {str(row.get("model")) for row in rows}
                        ),
                        "price_versions": sorted(
                            {str(row.get("price_version")) for row in rows}
                        ),
                        "attempts": len(rows),
                        "estimated_records": sum(
                            1 for row in rows if int(row.get("estimated") or 0)
                        ),
                        "prompt_tokens": sum(
                            int(row.get("prompt_tokens") or 0) for row in rows
                        ),
                        "completion_tokens": sum(
                            int(row.get("completion_tokens") or 0) for row in rows
                        ),
                    }
                )
        except Exception:  # provenance is an observer, never a chat dependency
            self.metrics.inc(
                "lares_trace_dropped_total", labels={"reason": "usage_summary"}
            )
        finally:
            trace.finish()

    def _extract_and_write(
        self, context: Dict[str, Any], turn: int
    ) -> Dict[str, Any]:
        """Run or queue the agent-path extraction for a settled turn."""

        record = self._extraction_record(context, turn)
        if self.async_extraction:
            self._queue_extraction(record)
            return {"status": "queued"}

        summary = self._apply_extraction(record)
        summary["status"] = "applied"
        return summary

    def _finalize_reply(
        self,
        context: Dict[str, Any],
        reply: str,
        turn: int,
        *,
        engine: Optional[str] = None,
        extraction: Optional[Dict[str, Any]] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Persist the assistant turn and run the agent path."""

        resolved_engine = engine or self._engine_name()
        delivered, screen_verdict = self._screen_reply(reply)
        critic = score_reply(context["spec"], delivered)
        grounded = ground_reply(delivered, list(candidates or []))

        meta: Dict[str, Any] = {}
        if screen_verdict["action"] != "allow":
            meta["screened"] = True
            meta["screen_action"] = screen_verdict.get("action")
        if candidates is not None:
            # The attribution decision is the audit record for a citation: the
            # message and its grounding move together through DSAR/retention.
            meta["citations"] = grounded["citations"]
            meta["grounding"] = grounded["grounding"]

        assistant = self._append_message(
            context["conversation"]["id"],
            "assistant",
            delivered,
            turn,
            engine=resolved_engine,
            meta=meta,
        )
        if screen_verdict["action"] != "allow":
            self.repo.append_moderation(
                {
                    "content_type": "message",
                    "content_id": assistant["id"],
                    "action": "screened",
                    "labels": list(screen_verdict.get("labels") or []),
                    "reporter_id": "system:safety",
                    "reason": "output policy: "
                    + str(screen_verdict.get("action")),
                    "created_at": self.now(),
                }
            )

        self._append_event(
            "message.assistant",
            {"turn": turn, "engine": resolved_engine},
            session_id=context["conversation"]["id"],
        )

        if extraction is None:
            extraction = self._extract_and_write(context, turn)

        relationship = self._touch_relationship(
            context["character"]["id"], context["user_id"], self.now()
        )
        state = self.repo.get_state(context["character"]["id"]) or LarState(
            lar_id=context["character"]["id"]
        )
        interact(state, self.now(), sentiment=0.1)
        self.repo.save_state(state)

        return {
            "reply": delivered,
            "engine": resolved_engine,
            "critic": critic,
            "extraction": extraction,
            "memories_used": [],
            "memory_written": [],
            "relationship": relationship,
            "turn": turn,
            "citations": grounded["citations"],
            "grounding": grounded["grounding"],
        }

    def post_message(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = self.now() if now is None else now
        context = self._chat_prelude(conversation_id, payload, now)

        trace = self._start_trace(context)
        result: Dict[str, Any] = {"engine": "error"}
        with capture_trace(trace):
            try:
                if context["verdict"]["action"] == "support":
                    with trace.span("safety.bypass", {"verdict": "support"}):
                        result = self._post_message_body(context, now)
                else:
                    result = self._post_message_body(context, now)
            except BaseException:
                trace.status = "error"
                raise
            finally:
                trace.set(
                    {
                        "tenant_id": current_tenant(),
                        "character_id": context["character"]["id"],
                        "conversation_id": context["conversation"]["id"],
                        "turn": context["turn"],
                        "engine": result.get("engine") or "error",
                    }
                )
                self._finish_trace(trace)
        return result

    def _post_message_body(
        self, context: Dict[str, Any], now: float
    ) -> Dict[str, Any]:
        conversation_id = context["conversation"]["id"]
        if context["verdict"]["action"] == "support":
            assistant = self._append_message(
                conversation_id,
                "assistant",
                SUPPORT_REPLY,
                context["turn"],
                engine="safety",
            )
            self.repo.append_moderation(
                {
                    "content_type": "message",
                    "content_id": assistant["id"],
                    "action": "support",
                    "labels": context["verdict"]["labels"],
                    "reporter_id": context["user_id"],
                    "reason": "self_harm",
                }
            )
            self._append_event(
                "message.assistant",
                {"turn": context["turn"], "engine": "safety"},
                session_id=conversation_id,
            )
            grounded = ground_reply(SUPPORT_REPLY, [])
            return {
                "reply": SUPPORT_REPLY,
                "engine": "safety",
                "memories_used": [],
                "critic": None,
                "memory_written": [],
                "relationship": self._relationship(
                    context["character"]["id"], context["user_id"]
                ),
                "turn": context["turn"],
                "citations": grounded["citations"],
                "grounding": grounded["grounding"],
            }

        extraction = self._contradiction_extraction(context, context["turn"])
        used, candidates = self._retrieve_memories_with_candidates(
            context["character"]["id"],
            context["branch"],
            context["text"],
            now,
        )
        with usage_context(
            tenant_id=current_tenant(),
            user_id=context["user_id"],
            character_id=context["character"]["id"],
            conversation_id=conversation_id,
            turn_id=str(context["turn"]),
            trace_id=current_trace_id(),
        ):
            reply = self.gateway.reply(
                context["spec"],
                used,
                context["text"],
                history=context["history"],
            )

        result = self._finalize_reply(
            context,
            reply,
            context["turn"],
            extraction=extraction,
            candidates=candidates,
        )
        result["memories_used"] = [memory.to_dict() for memory in used]
        result["memory_written"] = [
            memory
            for memory in self.repo.list_memories(
                context["character"]["id"], context["branch"]
            )
            if memory.source_turn == context["turn"]
            and memory.source_id == context["user_message"]["id"]
        ]
        if result["extraction"].get("status") == "applied":
            result["memory_written"] = [
                memory.to_dict() for memory in result["memory_written"]
            ]
        else:
            result["memory_written"] = []
        return result

    def open_stream(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        headers: Optional[Dict[str, str]] = None,
        *,
        now: Optional[float] = None,
    ) -> StreamHandle:
        """Authenticate and start a streaming reply."""

        principal = authenticate(
            headers or {},
            static_token=self.token,
            auth_secret=self.auth_secret,
            oidc_verifier=self.oidc_verifier,
        )
        if principal is None:
            principal = {
                "sub": "local",
                "mode": "local",
                "tenant_id": "default",
                "roles": ["admin"],
            }
        set_principal(principal)
        try:
            return self.stream_message(conversation_id, payload, now=now)
        except Exception:
            self.clear_principal()
            raise

    def clear_principal(self) -> None:
        set_principal({})

    def stream_message(
        self,
        conversation_id: str,
        payload: Dict[str, Any],
        *,
        now: Optional[float] = None,
    ) -> StreamHandle:
        """Stream a memory-grounded reply token by token.

        The generator yields ``{"event": "chunk", "text": ...}`` frames and a
        final ``{"event": "done", "payload": ...}`` frame. Finalization runs in
        ``finally`` so the turn is persisted even if the client disconnects
        mid-stream.
        """

        now = self.now() if now is None else now
        context = self._chat_prelude(conversation_id, payload, now)
        trace = self._start_trace(context)

        if context["verdict"]["action"] == "support":
            trace.set(
                {
                    "tenant_id": current_tenant(),
                    "character_id": context["character"]["id"],
                    "conversation_id": conversation_id,
                    "turn": context["turn"],
                    "engine": "safety",
                }
            )
            with capture_trace(trace):
                with trace.span("safety.bypass", {"verdict": "support"}):
                    handle = StreamHandle(
                        meta={
                            "turn": context["turn"],
                            "engine": "safety",
                            "critic": None,
                        },
                        events=self._support_stream(context),
                    )
            trace.finish()
            return handle

        with capture_trace(trace):
            extraction = self._contradiction_extraction(context, context["turn"])
            used, candidates = self._retrieve_memories_with_candidates(
                context["character"]["id"],
                context["branch"],
                context["text"],
                now,
            )

        streamer = getattr(self.gateway, "stream_reply", None)
        if streamer is None:
            def streamer(spec, memories, user_text, history=()):
                for chunk in str(
                    self.gateway.reply(spec, memories, user_text, history=history)
                ).split(" "):
                    yield chunk + " "

        engine = self._engine_name()
        trace.set(
            {
                "tenant_id": current_tenant(),
                "character_id": context["character"]["id"],
                "conversation_id": conversation_id,
                "turn": context["turn"],
                "engine": engine,
            }
        )
        meta = {
            "turn": context["turn"],
            "engine": engine,
            "critic": None,
        }
        handle = StreamHandle(
            meta=meta,
            events=self._stream_events(
                context,
                used,
                streamer,
                engine,
                extraction=extraction,
                trace=trace,
                candidates=candidates,
            ),
        )
        return handle

    def _support_stream(self, context: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        turn = context["turn"]
        assistant = self._append_message(
            context["conversation"]["id"],
            "assistant",
            SUPPORT_REPLY,
            turn,
            engine="safety",
        )
        self.repo.append_moderation(
            {
                "content_type": "message",
                "content_id": assistant["id"],
                "action": "support",
                "labels": context["verdict"]["labels"],
                "reporter_id": context["user_id"],
                "reason": "self_harm",
            }
        )
        self._append_event(
            "message.assistant",
            {"turn": turn, "engine": "safety"},
            session_id=context["conversation"]["id"],
        )
        for chunk in (SUPPORT_REPLY,):
            yield {"event": "chunk", "text": chunk}
        grounded = ground_reply(SUPPORT_REPLY, [])
        yield {
            "event": "done",
            "payload": {
                "reply": SUPPORT_REPLY,
                "engine": "safety",
                "critic": None,
                "memories_used": [],
                "memory_written": [],
                "relationship": self._relationship(
                    context["character"]["id"], context["user_id"]
                ),
                "turn": turn,
                "citations": grounded["citations"],
                "grounding": grounded["grounding"],
            },
        }

    def _stream_events(
        self,
        context: Dict[str, Any],
        used: List[Any],
        streamer: Callable[..., Iterator[str]],
        engine: str,
        *,
        extraction: Optional[Dict[str, Any]] = None,
        trace: Optional[Any] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        if trace is None:
            yield from self._stream_events_inner(
                context,
                used,
                streamer,
                engine,
                extraction=extraction,
                candidates=candidates,
            )
            return
        with capture_trace(trace):
            try:
                yield from self._stream_events_inner(
                    context,
                    used,
                    streamer,
                    engine,
                    extraction=extraction,
                    candidates=candidates,
                )
            except BaseException:
                trace.status = "error"
                raise
            finally:
                self._finish_trace(trace)

    def _stream_events_inner(
        self,
        context: Dict[str, Any],
        used: List[Any],
        streamer: Callable[..., Iterator[str]],
        engine: str,
        *,
        extraction: Optional[Dict[str, Any]] = None,
        candidates: Optional[List[Dict[str, Any]]] = None,
    ) -> Iterator[Dict[str, Any]]:
        parts: List[str] = []
        stream_error: Optional[LaresError] = None
        started = time.monotonic()
        first_delta = True
        with usage_context(
            tenant_id=current_tenant(),
            user_id=context["user_id"],
            character_id=context["character"]["id"],
            conversation_id=context["conversation"]["id"],
            turn_id=str(context["turn"]),
            trace_id=current_trace_id(),
        ):
            stream = None
            try:
                stream = streamer(
                    context["spec"],
                    used,
                    context["text"],
                    history=context["history"],
                )
                for delta in stream:
                    if first_delta:
                        first_delta = False
                        self.metrics.observe(
                            "lares_stream_ttft_seconds",
                            time.monotonic() - started,
                            labels={"engine": engine},
                        )
                    parts.append(delta)
                    yield {"event": "chunk", "text": delta}
            except LaresError as error:
                stream_error = error
                self.metrics.inc(
                    "lares_stream_errors_total", labels={"engine": engine}
                )
                yield {
                    "event": "error",
                    "payload": {"code": error.code, "message": error.message},
                }
            finally:
                # Close the leaf while the usage context is still installed:
                # a disconnect must bill the partial attempt with this turn's
                # tenant/conversation join keys, not defaults.
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
                reply = "".join(parts)
                if not reply.strip():
                    reply = STREAM_ERROR_REPLY
                payload = self._finalize_reply(
                    context,
                    reply,
                    context["turn"],
                    engine=engine,
                    extraction=extraction,
                    candidates=candidates,
                )
                payload["memories_used"] = [memory.to_dict() for memory in used]
                if payload["extraction"].get("status") == "applied":
                    payload["memory_written"] = [
                        memory.to_dict()
                        for memory in self.repo.list_memories(
                            context["character"]["id"], context["branch"]
                        )
                        if memory.source_turn == context["turn"]
                        and memory.source_id == context["user_message"]["id"]
                    ]
                else:
                    payload["memory_written"] = []

        if stream_error is None:
            yield {"event": "done", "payload": payload}

    def regenerate(
        self, conversation_id: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        conversation = self._require_conversation(conversation_id)
        character = self._require_character(conversation["character_id"])
        spec = PersonaSpec.from_card(character["card"])

        messages = self.repo.list_messages(conversation_id)
        assistant_index = None
        for index in range(len(messages) - 1, -1, -1):
            if messages[index]["role"] == "assistant":
                assistant_index = index
                break
        if assistant_index is None:
            raise ApiError(400, "bad_request", "no assistant message to regenerate")

        user_index = None
        for index in range(assistant_index - 1, -1, -1):
            if messages[index]["role"] == "user":
                user_index = index
                break
        if user_index is None:
            raise ApiError(400, "bad_request", "no user message before the assistant reply")

        user_text = messages[user_index]["text"]
        history = self._history(conversation_id, before_index=user_index)
        turn = int(messages[assistant_index].get("turn") or 0)
        trace = start_turn_trace(
            self.repo,
            conversation_id=conversation_id,
            turn=turn,
            tenant_id=current_tenant(),
            user_id=conversation["user_id"],
            metrics=self.metrics,
            enabled=self.trace_enabled,
            clock=self.now,
        )
        trace.set(
            {
                "tenant_id": current_tenant(),
                "character_id": character["id"],
                "conversation_id": conversation_id,
                "turn": turn,
                "engine": self._engine_name(),
                "regenerated": True,
            }
        )
        with capture_trace(trace):
            try:
                used, candidates = self._retrieve_memories_with_candidates(
                    character["id"],
                    conversation["branch_id"],
                    user_text,
                    self.now(),
                )
                with usage_context(
                    tenant_id=current_tenant(),
                    user_id=conversation["user_id"],
                    character_id=character["id"],
                    conversation_id=conversation_id,
                    turn_id=str(turn),
                    trace_id=current_trace_id(),
                ):
                    reply = self.gateway.reply(
                        spec, used, user_text, history=history
                    )
                delivered, screen_verdict = self._screen_reply(reply)
                critic = score_reply(spec, delivered)
                grounded = ground_reply(delivered, candidates)

                messages[assistant_index]["text"] = delivered
                messages[assistant_index]["engine"] = self._engine_name()
                messages[assistant_index].setdefault("meta", {})
                messages[assistant_index]["meta"]["citations"] = grounded["citations"]
                messages[assistant_index]["meta"]["grounding"] = grounded["grounding"]
                if screen_verdict["action"] != "allow":
                    messages[assistant_index]["meta"]["screened"] = True
                    messages[assistant_index]["meta"]["screen_action"] = (
                        screen_verdict.get("action")
                    )
                    self.repo.append_moderation(
                        {
                            "content_type": "message",
                            "content_id": messages[assistant_index]["id"],
                            "action": "screened",
                            "labels": list(screen_verdict.get("labels") or []),
                            "reporter_id": conversation["user_id"],
                            "reason": "output policy: "
                            + str(screen_verdict.get("action")),
                            "created_at": self.now(),
                        }
                    )
                self.repo.replace_messages(conversation_id, messages)
                self._append_event(
                    "message.regenerated",
                    {"turn": turn},
                    session_id=conversation_id,
                )
            except BaseException:
                trace.status = "error"
                raise
            finally:
                self._finish_trace(trace)
        return {
            "reply": delivered,
            "engine": self._engine_name(),
            "critic": critic,
            "memories_used": [memory.to_dict() for memory in used],
            "turn": turn,
            "message_id": messages[assistant_index]["id"],
            "citations": grounded["citations"],
            "grounding": grounded["grounding"],
        }

    def _append_message(
        self,
        conversation_id: str,
        role: str,
        text: str,
        turn: int,
        *,
        engine: Optional[str] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        message = {
            "id": "msg_" + uuid.uuid4().hex[:12],
            "conversation_id": conversation_id,
            "role": role,
            "text": text,
            "turn": int(turn),
            "sequence": int(turn) * 2 + (0 if role == "user" else 1),
            "engine": engine,
            "created_at": self.now(),
            "meta": dict(meta or {}),
        }
        self.repo.append_message(message)
        return message

    # ---------------------------------------------------------------- memories
    def list_memories(
        self,
        character_id: str,
        *,
        branch: Optional[str] = None,
        include_all: bool = False,
    ) -> List[Dict[str, Any]]:
        self._require_character(character_id)
        return [
            memory.to_dict()
            for memory in self.repo.list_memories(character_id, branch, include_all)
        ]

    def correct_memory(self, memory_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        old = self.repo.get_memory(memory_id)
        if old is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = old.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))

        text = require_str(payload, "text", max_length=MAX_TEXT)

        corrected = new_memory(
            old.kind,
            text,
            importance=max(old.importance, 0.7),
            confidence=0.9,
            created_at=self.now(),
            branch_id=old.branch_id,
            source_turn=old.source_turn,
            source_id=old.source_id,
            meta=dict(old.meta, corrected_from=old.id),
        )
        old.status = "superseded"
        old.meta["superseded_by"] = corrected.id
        self.repo.save_memory(old)
        self.repo.save_memory(corrected)
        self._embed_and_store([corrected])
        self._append_event(
            "memory.corrected",
            {"old_id": old.id, "new_id": corrected.id},
        )
        return {"memory": corrected.to_dict(), "superseded": old.to_dict()}

    def delete_memory(self, memory_id: str) -> Dict[str, Any]:
        memory = self.repo.get_memory(memory_id)
        if memory is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = memory.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))
        now = self.now()
        token = uuid.uuid4().hex
        actor = str(current_principal().get("sub") or "operator")
        revision = int(memory.meta.get("revision") or 0)
        soft_delete(memory, token=token, now=now, actor=actor)
        memory.meta["previous_revision"] = revision
        memory.meta["tombstone_reason"] = "delete"
        memory.meta["revision"] = revision + 1
        self.repo.save_memory(memory)
        decision_id = hashlib.sha256(
            (
                f"{memory.id}:{token}:{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.tombstoned",
            {
                "user_id": memory.meta.get("user_id"),
                "actor": actor,
                "id": memory.id,
                "undo_token": token,
                "policy": UNDO_POLICY,
                "policy_version": UNDO_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "memory": memory.to_dict(),
            "undo_token": token,
            "undo_expires_at": now + UNDO_WINDOW_SECONDS,
            "decision_id": decision_id,
        }

    def pin_memory(self, memory_id: str, *, pinned: bool) -> Dict[str, Any]:
        """Pin (or unpin) a relic. Pinned relics never decay."""

        memory = self.repo.get_memory(memory_id)
        if memory is None:
            raise ApiError(404, "not_found", "memory not found")
        character_id = memory.meta.get("character_id")
        if current_principal() and character_id:
            self._require_character(str(character_id))

        if pinned:
            memory.meta["pinned"] = True
        else:
            memory.meta.pop("pinned", None)
        self.repo.save_memory(memory)
        self._append_event(
            "memory.pinned" if pinned else "memory.unpinned", {"id": memory.id}
        )
        return {"memory": memory.to_dict()}

    # --------------------------------------------------------- bulk memory ops
    def preview_bulk_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve a bulk selector and return a signed, preview-only plan."""

        return self._bulk_memories(payload, execute=False)

    def bulk_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a previously previewed bulk plan.

        The signed token is the source of truth for which ids may change: a
        filter is re-evaluated only at preview time, so a turn created between
        preview and confirmation can never be swept in silently.
        """

        return self._bulk_memories(payload, execute=True)

    def _bulk_memories(
        self, payload: Dict[str, Any], *, execute: bool
    ) -> Dict[str, Any]:
        operation = require_str(payload, "operation", max_length=16).lower()
        if operation not in ("patch", "delete"):
            raise ApiError(400, "bad_request", "operation must be patch or delete")

        selector = payload.get("selector")
        if selector is None:
            selector = payload.get("filter") or {}
        if not isinstance(selector, dict):
            raise ApiError(400, "bad_request", "selector must be an object")
        selector = dict(selector)
        ids = payload.get("ids")
        if ids is not None:
            if not isinstance(ids, list) or not all(
                isinstance(item, str) for item in ids
            ):
                raise ApiError(400, "bad_request", "ids must be a list of strings")
            selector["ids"] = list(ids)
        if not selector:
            raise ApiError(
                400,
                "bad_request",
                "selector or ids is required for a bulk operation",
            )

        patch: Dict[str, Any] = {}
        if operation == "patch":
            patch = self._bulk_patch(payload.get("patch"))
        elif "patch" in payload:
            raise ApiError(400, "bad_request", "delete does not accept a patch")
        hard = payload.get("hard", False)
        if not isinstance(hard, bool):
            raise ApiError(400, "bad_request", "hard must be a boolean")
        if hard and operation != "delete":
            raise ApiError(400, "bad_request", "hard is only valid for delete")

        request_hash = hashlib.sha256(
            json.dumps(
                {
                    "operation": operation,
                    "selector": selector,
                    "patch": patch,
                    "hard": hard,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        actor = str(current_principal().get("sub") or "operator")

        if execute:
            token = require_str(
                payload, "confirmation_token", max_length=500000
            )
            try:
                claims = verify_control(
                    token, self._control_secret, now=self.now()
                )
            except ControlTokenExpired as error:
                raise ApiError(410, "confirmation_expired", str(error))
            except Exception as error:
                raise ApiError(403, "invalid_confirmation", str(error))
            if claims.get("kind") != "memory.bulk":
                raise ApiError(403, "invalid_confirmation", "wrong token kind")
            if claims.get("tenant") != current_tenant():
                raise ApiError(403, "invalid_confirmation", "tenant mismatch")
            if str(claims.get("sub") or "") != str(
                current_principal().get("sub") or ""
            ):
                raise ApiError(403, "invalid_confirmation", "principal mismatch")
            if claims.get("request_hash") != request_hash:
                raise ApiError(
                    403,
                    "invalid_confirmation",
                    "confirmation does not match this request",
                )
            selected_ids = [str(item) for item in claims.get("ids") or []]
            expected = {
                str(key): str(value)
                for key, value in (claims.get("expected") or {}).items()
            }
            return self._apply_bulk(
                operation,
                selected_ids,
                expected,
                patch,
                actor=actor,
                decision_id=str(claims.get("decision_id") or ""),
                hard=bool(claims.get("hard")),
            )

        selected, missing = self._select_bulk_memories(selector)
        truncated = len(selected) > MAX_BULK_MEMORIES
        selected = selected[:MAX_BULK_MEMORIES]
        expected = {
            memory.id: self._bulk_state(memory)
            for memory in selected
        }
        decision_id = hashlib.sha256(
            (
                request_hash
                + ":"
                + ",".join(sorted(expected))
            ).encode("utf-8")
        ).hexdigest()
        token, expires_at = sign_control(
            {
                "kind": "memory.bulk",
                "tenant": current_tenant(),
                "sub": str(current_principal().get("sub") or ""),
                "operation": operation,
                "ids": [memory.id for memory in selected],
                "expected": expected,
                "patch": patch,
                "hard": hard,
                "request_hash": request_hash,
                "decision_id": decision_id,
            },
            self._control_secret,
            ttl=BULK_CONFIRM_TTL,
            now=self.now(),
        )
        self._append_event(
            "memory.bulk_previewed",
            {
                "user_id": actor if actor != "operator" else None,
                "operation": operation,
                "matched": len(selected),
                "missing": len(missing),
                "truncated": truncated,
                "hard": hard,
                "decision_id": decision_id,
            },
        )
        result: Dict[str, Any] = {
            "operation": operation,
            "matched": len(selected),
            "truncated": truncated,
            "missing_ids": missing,
            "hard": hard,
            "decision_id": decision_id,
            "confirmation_token": token,
            "expires_at": expires_at,
            "samples": [memory.to_dict() for memory in selected[:BULK_PREVIEW_SAMPLES]],
            "diffs": [
                self._bulk_diff(memory, operation, patch, hard=hard)
                for memory in selected[:BULK_PREVIEW_DIFFS]
            ],
        }
        if len(selected) > BULK_PREVIEW_DIFFS:
            result["diffs_truncated"] = True
        return result

    def _bulk_patch(self, raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict) or not raw:
            raise ApiError(400, "bad_request", "patch must be a non-empty object")
        unknown = sorted(set(raw) - set(BULK_PATCH_FIELDS))
        if unknown:
            raise ApiError(
                400,
                "bad_request",
                "unsupported patch field: " + ", ".join(unknown),
            )
        patch: Dict[str, Any] = {}
        if "text" in raw:
            patch["text"] = require_str(raw, "text", max_length=MAX_TEXT)
        if "importance" in raw:
            patch["importance"] = require_number(
                raw, "importance", minimum=0.0, maximum=1.0
            )
        if "pinned" in raw:
            if not isinstance(raw["pinned"], bool):
                raise ApiError(400, "bad_request", "pinned must be a boolean")
            patch["pinned"] = raw["pinned"]
        return patch

    def _visible_memory(self, memory: Any) -> bool:
        owner_tenant = memory.meta.get("tenant_id")
        if owner_tenant is not None and str(owner_tenant) != current_tenant():
            return False
        character_id = memory.meta.get("character_id")
        if character_id:
            try:
                self._require_character(str(character_id))
            except ApiError:
                return False
        return True

    def _select_bulk_memories(
        self, selector: Dict[str, Any]
    ) -> Tuple[List[Any], List[str]]:
        requested = selector.get("ids")
        missing: List[str] = []
        selected: List[Any] = []
        if requested is not None:
            if not isinstance(requested, list) or not all(
                isinstance(item, str) for item in requested
            ):
                raise ApiError(400, "bad_request", "ids must be a list of strings")
            if len(selector) > 1:
                raise ApiError(
                    400,
                    "bad_request",
                    "ids cannot be combined with filter fields",
                )
            if len(requested) > MAX_BULK_MEMORIES * 4:
                raise ApiError(
                    400,
                    "bad_request",
                    "too many ids; preview at most {} at a time".format(
                        MAX_BULK_MEMORIES * 4
                    ),
                )
            for memory_id in dict.fromkeys(requested):
                memory = self.repo.get_memory(memory_id)
                if memory is None or not self._visible_memory(memory):
                    missing.append(memory_id)
                else:
                    selected.append(memory)
            selected.sort(key=lambda item: (item.created_at, item.id))
            return selected, missing

        character_id = selector.get("character_id")
        if character_id is not None:
            if not isinstance(character_id, str):
                raise ApiError(400, "bad_request", "character_id must be a string")
            self._require_character(character_id)
            pool = self.repo.list_memories(character_id, include_all=True)
        else:
            pool = self.repo.list_memories(include_all=True)

        status = selector.get("status", "active")
        if status not in set(("active", "superseded", "tombstoned", "any")):
            raise ApiError(400, "bad_request", "invalid status filter")
        branch = selector.get("branch")
        kinds = selector.get("kinds")
        if kinds is not None:
            if not isinstance(kinds, list) or not all(
                isinstance(item, str) for item in kinds
            ):
                raise ApiError(400, "bad_request", "kinds must be a list")
            allowed_kinds = set(kinds)
        else:
            allowed_kinds = None
        scope = selector.get("scope")
        if scope is not None and scope not in SCOPES:
            raise ApiError(400, "bad_request", "invalid scope")
        scope_id = selector.get("scope_id")
        text_contains = selector.get("text_contains")
        if text_contains is not None:
            if not isinstance(text_contains, str) or not text_contains.strip():
                raise ApiError(400, "bad_request", "text_contains must be text")
            if len(text_contains) > 200:
                raise ApiError(
                    400, "bad_request", "text_contains is capped at 200 chars"
                )
            needle = text_contains.casefold()
        else:
            needle = None
        pinned = selector.get("pinned")
        if pinned is not None and not isinstance(pinned, bool):
            raise ApiError(400, "bad_request", "pinned must be a boolean")

        for memory in pool:
            if status != "any" and memory.status != status:
                continue
            if branch is not None and memory.branch_id != branch:
                continue
            if allowed_kinds is not None and memory.kind not in allowed_kinds:
                continue
            if scope is not None and memory_scope(memory) != scope:
                continue
            if scope_id is not None and str(
                memory_scope_id(memory) or ""
            ) != str(scope_id):
                continue
            if pinned is not None and bool(memory.meta.get("pinned")) != pinned:
                continue
            if needle is not None and needle not in (memory.text or "").casefold():
                continue
            if not self._visible_memory(memory):
                continue
            selected.append(memory)
        selected.sort(key=lambda item: (item.created_at, item.id))
        return selected, missing

    @staticmethod
    def _bulk_state(memory: Any) -> str:
        """A content hash a preview can compare-and-set against.

        It covers every field a bulk patch can change plus the rest of
        ``meta``, so a concurrent pin, correction, or tombstone invalidates the
        preview even though the counter is only used for display.
        """

        payload = {
            "kind": memory.kind,
            "text": memory.text,
            "importance": round(float(memory.importance), 6),
            "confidence": round(float(memory.confidence), 6),
            "status": memory.status,
            "meta": {
                key: value
                for key, value in (memory.meta or {}).items()
                if key not in ("revision", "updated_at", "updated_by")
            },
        }
        return hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, ensure_ascii=False, default=str
            ).encode("utf-8")
        ).hexdigest()[:16]

    @staticmethod
    def _bulk_diff(
        memory: Any, operation: str, patch: Dict[str, Any], *, hard: bool = False
    ) -> Dict[str, Any]:
        before = {
            "text": memory.text,
            "importance": memory.importance,
            "pinned": bool(memory.meta.get("pinned")),
            "status": memory.status,
            "state_hash": App._bulk_state(memory),
        }
        if operation == "delete":
            after = {
                **before,
                "status": "deleted" if hard else "tombstoned",
                "hard": hard,
            }
        else:
            after = dict(before)
            after.update(patch)
        return {"id": memory.id, "before": before, "after": after}

    def _apply_bulk(
        self,
        operation: str,
        ids: List[str],
        expected: Dict[str, str],
        patch: Dict[str, Any],
        *,
        actor: str,
        decision_id: str,
        hard: bool = False,
    ) -> Dict[str, Any]:
        now = self.now()
        results: List[Dict[str, Any]] = []
        changed: List[Any] = []
        changed_text = False
        counts = {"applied": 0, "conflict": 0, "not_found": 0, "failed": 0}
        undo_token = None
        if operation == "delete" and not hard:
            undo_token = uuid.uuid4().hex
        for memory_id in ids:
            memory = self.repo.get_memory(memory_id)
            if memory is None or not self._visible_memory(memory):
                counts["not_found"] += 1
                results.append({"id": memory_id, "status": "not_found"})
                continue
            state = self._bulk_state(memory)
            if state != expected.get(memory_id, state):
                counts["conflict"] += 1
                results.append(
                    {
                        "id": memory_id,
                        "status": "conflict",
                        "expected_state": expected.get(memory_id),
                        "actual_state": state,
                    }
                )
                continue
            revision = int(memory.meta.get("revision") or 0)
            try:
                if operation == "patch":
                    if "text" in patch:
                        memory.text = str(patch["text"])
                        changed_text = True
                    if "importance" in patch:
                        memory.importance = float(patch["importance"])
                    if "pinned" in patch:
                        if patch["pinned"]:
                            memory.meta["pinned"] = True
                        else:
                            memory.meta.pop("pinned", None)
                    memory.meta["updated_at"] = now
                    memory.meta["updated_by"] = actor
                    memory.meta["revision"] = revision + 1
                    self.repo.save_memory(memory)
                    changed.append(memory)
                    counts["applied"] += 1
                    results.append(
                        {
                            "id": memory_id,
                            "status": "applied",
                            "revision": revision + 1,
                        }
                    )
                    continue
                if hard:
                    delete = getattr(self.repo, "delete_memory", None)
                    if delete is None:  # pragma: no cover - contract guard
                        raise RuntimeError("repository has no hard delete")
                    if not delete(memory_id):
                        counts["not_found"] += 1
                        results.append({"id": memory_id, "status": "not_found"})
                        continue
                    changed.append(memory)
                    counts["applied"] += 1
                    results.append(
                        {"id": memory_id, "status": "deleted", "hard": True}
                    )
                    continue
                # Soft delete: the tombstone carries the exact prior meta and a
                # 24-hour undo token. The revision bump only guards later edits;
                # undo restores the prior revision from previous_meta.
                soft_delete(memory, token=str(undo_token), now=now, actor=actor)
                memory.meta["previous_revision"] = revision
                memory.meta["tombstone_reason"] = "bulk delete"
                memory.meta["revision"] = revision + 1
                self.repo.save_memory(memory)
                changed.append(memory)
                counts["applied"] += 1
                results.append(
                    {
                        "id": memory_id,
                        "status": "applied",
                        "revision": revision + 1,
                        "undo_token": undo_token,
                    }
                )
            except Exception as error:  # one bad row must not abort the rest
                counts["failed"] += 1
                results.append(
                    {
                        "id": memory_id,
                        "status": "failed",
                        "error": type(error).__name__,
                    }
                )
        if changed_text:
            self._embed_and_store(
                [memory for memory in changed if memory.status == "active"]
            )
        # Events are attributed to the relic owner so the subject's activity
        # feed and DSAR erase both see them; the actor is recorded separately.
        groups: Dict[Optional[str], List[str]] = {}
        for memory in changed:
            owner = memory.meta.get("user_id")
            groups.setdefault(str(owner) if owner else None, []).append(memory.id)
        for owner, changed_ids in groups.items():
            self._append_event(
                "memory.bulk_patched"
                if operation == "patch"
                else ("memory.bulk_purged" if hard else "memory.bulk_deleted"),
                {
                    "user_id": owner,
                    "actor": actor,
                    "ids": changed_ids,
                    "applied": len(changed_ids),
                    "conflict": counts["conflict"],
                    "not_found": counts["not_found"],
                    "failed": counts["failed"],
                    "hard": hard,
                    "decision_id": decision_id,
                    **({"undo_token": undo_token} if undo_token else {}),
                },
            )
        response: Dict[str, Any] = {
            "operation": operation,
            "results": results,
            "applied": counts["applied"],
            "conflict": counts["conflict"],
            "not_found": counts["not_found"],
            "failed": counts["failed"],
            "hard": hard,
            "decision_id": decision_id,
        }
        if undo_token:
            response["undo_token"] = undo_token
            response["undo_expires_at"] = now + UNDO_WINDOW_SECONDS
        return response

    # ---------------------------------------------------------- forget topic
    def preview_forget_topic(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Preview the cluster a ``forget-topic`` request would delete."""

        return self._forget_topic(payload, execute=False)

    def forget_topic(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a previously previewed ``forget-topic`` plan."""

        return self._forget_topic(payload, execute=True)

    def _forget_topic(
        self, payload: Dict[str, Any], *, execute: bool
    ) -> Dict[str, Any]:
        topic = require_str(payload, "topic", max_length=MAX_FORGET_TOPIC_LENGTH)
        selector = payload.get("selector") or {}
        if not isinstance(selector, dict):
            raise ApiError(400, "bad_request", "selector must be an object")
        selector = dict(selector)
        selector["status"] = "active"
        raw_threshold = payload.get("threshold", FORGET_TOPIC_THRESHOLD)
        if isinstance(raw_threshold, bool) or not isinstance(
            raw_threshold, (int, float)
        ):
            raise ApiError(400, "bad_request", "threshold must be a number")
        threshold = float(raw_threshold)
        if not 0.0 < threshold <= 1.0:
            raise ApiError(400, "bad_request", "threshold must be in (0, 1]")

        raw_exclude = payload.get("exclude_ids") or []
        if not isinstance(raw_exclude, list):
            raise ApiError(400, "bad_request", "exclude_ids must be an array")
        exclude_ids = sorted(
            {str(item) for item in raw_exclude if str(item).strip()}
        )
        if len(exclude_ids) > FORGET_TOPIC_MAX_CANDIDATES:
            raise ApiError(
                400,
                "bad_request",
                "exclude_ids is capped at {}".format(FORGET_TOPIC_MAX_CANDIDATES),
            )

        request_hash = hashlib.sha256(
            json.dumps(
                {
                    "topic_hash": hashlib.sha256(
                        normalize_pattern(topic).encode("utf-8")
                    ).hexdigest(),
                    "selector": selector,
                    "threshold": threshold,
                    "exclude_ids": exclude_ids,
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
        actor = str(current_principal().get("sub") or "operator")

        if execute:
            token = require_str(
                payload, "confirmation_token", max_length=500000
            )
            try:
                claims = verify_control(
                    token, self._control_secret, now=self.now()
                )
            except ControlTokenExpired as error:
                raise ApiError(410, "confirmation_expired", str(error))
            except Exception as error:
                raise ApiError(403, "invalid_confirmation", str(error))
            if claims.get("kind") != "memory.forget_topic":
                raise ApiError(403, "invalid_confirmation", "wrong token kind")
            if claims.get("tenant") != current_tenant():
                raise ApiError(403, "invalid_confirmation", "tenant mismatch")
            if str(claims.get("sub") or "") != str(
                current_principal().get("sub") or ""
            ):
                raise ApiError(403, "invalid_confirmation", "principal mismatch")
            if claims.get("request_hash") != request_hash:
                raise ApiError(
                    403,
                    "invalid_confirmation",
                    "confirmation does not match this request",
                )
            ids = [str(item) for item in claims.get("ids") or []]
            expected = {
                str(key): str(value)
                for key, value in (claims.get("expected") or {}).items()
            }
            result = self._apply_bulk(
                "delete",
                ids,
                expected,
                {},
                actor=actor,
                decision_id=str(claims.get("decision_id") or ""),
            )
            result["topic"] = topic
            return result

        selected, missing = self._select_bulk_memories(selector)
        embeddings = None
        get_embeddings = getattr(self.repo, "get_embeddings", None)
        if get_embeddings is not None and selected:
            try:
                embeddings = get_embeddings([memory.id for memory in selected])
            except Exception:  # pragma: no cover - defensive adapter failure
                embeddings = None
        vectors = self._embed_texts([topic])
        topic_vector = vectors[0] if vectors else None
        matches = match_topic(
            selected,
            topic,
            topic_vector=topic_vector,
            embeddings=embeddings,
            threshold=threshold,
            limit=FORGET_TOPIC_MAX_CANDIDATES + 1,
        )
        if exclude_ids:
            excluded = set(exclude_ids)
            matches = [row for row in matches if row["id"] not in excluded]
        truncated = len(matches) > FORGET_TOPIC_MAX_CANDIDATES
        matches = matches[:FORGET_TOPIC_MAX_CANDIDATES]
        expected = {
            row["id"]: self._bulk_state(
                next(memory for memory in selected if memory.id == row["id"])
            )
            for row in matches
        }
        decision_id = hashlib.sha256(
            (
                request_hash
                + ":"
                + ",".join(sorted(expected))
                + f":{FORGET_TOPIC_POLICY}:{FORGET_TOPIC_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        token, expires_at = sign_control(
            {
                "kind": "memory.forget_topic",
                "tenant": current_tenant(),
                "sub": str(current_principal().get("sub") or ""),
                "ids": [row["id"] for row in matches],
                "expected": expected,
                "request_hash": request_hash,
                "decision_id": decision_id,
            },
            self._control_secret,
            ttl=FORGET_TOPIC_CONFIRM_TTL,
            now=self.now(),
        )
        self._append_event(
            "memory.forget_topic_previewed",
            {
                "user_id": actor if actor != "operator" else None,
                "topic_hash": hashlib.sha256(
                    normalize_pattern(topic).encode("utf-8")
                ).hexdigest(),
                "matched": len(matches),
                "missing": len(missing),
                "excluded": len(exclude_ids),
                "truncated": truncated,
                "threshold": threshold,
                "policy": FORGET_TOPIC_POLICY,
                "policy_version": FORGET_TOPIC_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "topic": topic,
            "matched": len(matches),
            "truncated": truncated,
            "missing_ids": missing,
            "excluded_ids": exclude_ids,
            "threshold": threshold,
            "policy": FORGET_TOPIC_POLICY,
            "policy_version": FORGET_TOPIC_POLICY_VERSION,
            "decision_id": decision_id,
            "confirmation_token": token,
            "expires_at": expires_at,
            "samples": matches[:FORGET_TOPIC_PREVIEW_SAMPLES],
            "diffs": [
                self._bulk_diff(
                    next(memory for memory in selected if memory.id == row["id"]),
                    "delete",
                    {},
                )
                for row in matches[:BULK_PREVIEW_DIFFS]
            ],
        }

    # ------------------------------------------------------------------ undo
    def undo_memories(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Restore every tombstone carrying ``undo_token`` within 24 hours.

        Rows past the window are reported, not silently restored. If nothing is
        restorable the response is ``410 undo_expired`` with the token, the
        expired ids, and an audit event, so a caller can distinguish "too late"
        from "no such tombstone".
        """

        token = require_str(payload, "undo_token", max_length=MAX_UNDO_TOKEN_LENGTH)
        now = self.now()
        actor = str(current_principal().get("sub") or "operator")
        matched = [
            memory
            for memory in self.repo.list_memories(include_all=True)
            if str(memory.meta.get("undo_token") or "") == token
            and self._visible_memory(memory)
        ]
        restored: List[Any] = []
        expired: List[Any] = []
        for memory in matched:
            if restore_tombstone(memory, now=now, window=UNDO_WINDOW_SECONDS):
                self.repo.save_memory(memory)
                restored.append(memory)
            else:
                expired.append(memory)

        if not restored:
            decision_id = hashlib.sha256(
                (
                    token
                    + ":"
                    + ",".join(sorted(memory.id for memory in matched))
                    + f":{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
                ).encode("utf-8")
            ).hexdigest()
            self._append_event(
                "memory.undo_failed",
                {
                    "user_id": (
                        expired[0].meta.get("user_id") if expired else None
                    ),
                    "actor": actor,
                    "expired_ids": [memory.id for memory in expired],
                    "reason": "undo_expired",
                    "policy": UNDO_POLICY,
                    "policy_version": UNDO_POLICY_VERSION,
                    "decision_id": decision_id,
                },
            )
            raise ApiError(
                410,
                "undo_expired",
                "no restorable tombstone for that token",
                extra={
                    "undo_token": token,
                    "restored": 0,
                    "expired": len(expired),
                    "expired_ids": [memory.id for memory in expired],
                    "decision_id": decision_id,
                },
            )

        owners: Dict[Optional[str], List[str]] = {}
        for memory in restored:
            owner = memory.meta.get("user_id")
            owners.setdefault(str(owner) if owner else None, []).append(memory.id)
        decision_id = hashlib.sha256(
            (
                token
                + ":"
                + ",".join(sorted(memory.id for memory in restored))
                + f":{UNDO_POLICY}:{UNDO_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        for owner, ids in owners.items():
            self._append_event(
                "memory.undo",
                {
                    "user_id": owner,
                    "actor": actor,
                    "ids": ids,
                    "expired_ids": [memory.id for memory in expired],
                    "undo_token": token,
                    "policy": UNDO_POLICY,
                    "policy_version": UNDO_POLICY_VERSION,
                    "decision_id": decision_id,
                },
            )
        return {
            "undo_token": token,
            "restored": len(restored),
            "expired": len(expired),
            "restored_ids": [memory.id for memory in restored],
            "expired_ids": [memory.id for memory in expired],
            "decision_id": decision_id,
        }

    # ------------------------------------------------------- do-not-remember
    def _pattern_owner(self, payload: Optional[Dict[str, Any]] = None) -> str:
        subject = current_principal().get("sub")
        if subject:
            return str(subject)
        if payload is not None and payload.get("user_id"):
            return str(payload["user_id"])
        return "keeper"

    def create_do_not_remember(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pattern = require_str(
            payload, "pattern", max_length=MAX_PATTERN_LENGTH
        )
        normalized = normalize_pattern(pattern)
        if len(pattern_tokens(normalized)) > MAX_PATTERN_TOKENS:
            raise ApiError(
                400,
                "bad_request",
                "pattern is capped at {} tokens".format(MAX_PATTERN_TOKENS),
            )
        owner = self._pattern_owner(payload)
        warning = pattern_warning(normalized)
        reason = payload.get("reason")
        meta: Dict[str, Any] = {}
        if reason is not None:
            meta["reason"] = require_str(
                payload, "reason", max_length=MAX_REASON
            )
        saved = self.repo.save_memory_pattern(
            {
                "tenant_id": current_tenant(),
                "user_id": owner,
                "pattern": normalized,
                "warning": warning,
                "created_at": self.now(),
                "meta": meta,
            }
        )
        pattern_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        decision_id = hashlib.sha256(
            (
                f"{current_tenant()}:{owner}:{pattern_hash}:"
                f"{PATTERN_POLICY}:{PATTERN_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.pattern_added",
            {
                "user_id": owner,
                "actor": str(current_principal().get("sub") or "operator"),
                "pattern_id": saved["id"],
                "pattern_hash": pattern_hash,
                "warning": bool(warning),
                "policy": PATTERN_POLICY,
                "policy_version": PATTERN_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "pattern": saved,
            "warning": warning,
            "decision_id": decision_id,
        }

    def list_do_not_remember(self, limit: int = MAX_DO_NOT_REMEMBER) -> Dict[str, Any]:
        owner = self._pattern_owner()
        rows = self.repo.list_memory_patterns(
            tenant_id=current_tenant(), user_id=owner, limit=limit
        )
        return {"patterns": rows, "count": len(rows)}

    def delete_do_not_remember(self, pattern_id: str) -> Dict[str, Any]:
        owner = self._pattern_owner()
        rows = self.repo.list_memory_patterns(
            tenant_id=current_tenant(), user_id=owner, limit=MAX_DO_NOT_REMEMBER
        )
        target = next((row for row in rows if row["id"] == pattern_id), None)
        if target is None:
            raise ApiError(404, "not_found", "pattern not found")
        self.repo.delete_memory_pattern(pattern_id)
        pattern_hash = hashlib.sha256(
            str(target.get("pattern") or "").encode("utf-8")
        ).hexdigest()
        decision_id = hashlib.sha256(
            (
                f"{current_tenant()}:{owner}:{pattern_id}:{pattern_hash}:"
                f"{PATTERN_POLICY}:{PATTERN_POLICY_VERSION}"
            ).encode("utf-8")
        ).hexdigest()
        self._append_event(
            "memory.pattern_removed",
            {
                "user_id": owner,
                "actor": str(current_principal().get("sub") or "operator"),
                "pattern_id": pattern_id,
                "pattern_hash": pattern_hash,
                "policy": PATTERN_POLICY,
                "policy_version": PATTERN_POLICY_VERSION,
                "decision_id": decision_id,
            },
        )
        return {
            "deleted": True,
            "pattern_id": pattern_id,
            "decision_id": decision_id,
        }

    # ------------------------------------------------------------- maintenance
    def run_maintenance(
        self,
        *,
        half_life: float = DEFAULT_HALF_LIFE,
        min_age_days: Optional[float] = None,
        consolidate: bool = True,
        now: Optional[float] = None,
        retention_days: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run one decay + consolidation pass over active relics."""

        report = run_maintenance_pass(
            self,
            now=now if now is not None else self.now(),
            half_life=half_life,
            min_age_days=self.consolidation_min_age_days
            if min_age_days is None
            else min_age_days,
            consolidate=consolidate,
            retention_days=self.retention_days
            if retention_days is None
            else retention_days,
        )
        return report.to_dict()

    def schedule_maintenance(
        self,
        *,
        delay: float = 0.0,
        recurring_interval: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Seed a maintenance job on the durable queue."""

        job = enqueue_maintenance_job(
            self,
            delay=delay,
            recurring_interval=recurring_interval,
            tenant_id=current_tenant(),
            now=self.now(),
        )
        return {"job": job, "status": "queued"}

    # -------------------------------------------------------------------- DSAR
    def _require_dsar_access(self, user_id: str) -> None:
        """Data-subject access is limited to the owner or an admin."""

        principal = current_principal()
        if principal and "admin" in (principal.get("roles") or []):
            return
        if principal and principal.get("mode") == "static":
            # The static service token is operator-equivalent.
            return
        if principal and principal.get("sub") == user_id:
            return
        if not (self.token or self.auth_secret):
            # Local mode with authentication disabled.
            return
        raise Forbidden("dsar access is limited to the account owner or an admin")

    def outbox_handlers(self) -> Dict[str, Any]:
        """Handlers the outbox dispatcher runs, keyed by event ``type``.

        The CLI resolves this same method, so ``lares events dispatch`` can
        never drift from what the server registers. It is empty until a
        producer exists: P01b-2b registers webhook delivery here. An empty map
        means dispatch refuses to claim anything rather than failing events
        into the dead-letter queue (#133).
        """

        return {}

    def dsar_export(self, user_id: str) -> Dict[str, Any]:
        """Export the stored data one user owns (GDPR art. 15).

        Sections and exemptions come from :mod:`lares.dsar`, the same inventory
        the erase guard checks. Only rows the subject **owns** are exported:
        erase also sweeps outbox rows that merely *reference* the subject, and
        handing those to the subject would leak another user's content, so they
        are named in ``exemptions`` instead of returned.
        """

        self._require_dsar_access(user_id)
        now = self.now()

        memories = [
            memory.to_dict()
            for memory in self.repo.list_memories(include_all=True)
            if memory.meta.get("user_id") == user_id
        ]

        conversations = []
        for conversation in self.repo.list_conversations():
            if conversation.get("user_id") != user_id:
                continue
            conversations.append(
                {
                    **conversation,
                    "messages": self.repo.list_messages(conversation["id"]),
                }
            )

        relationships = []
        for character in self.repo.list_characters():
            relationship = self.repo.get_relationship(character["id"], user_id)
            if relationship is not None:
                relationships.append(relationship)

        # Every capped section reports itself in ``truncated``: the section is
        # marked once the adapter returned the full cap, so a reader can never
        # mistake a cut window for "the subject has nothing more". The window is
        # measured **before** the ownership filter for ``moderation`` and
        # ``outbox``: filtering first would silently hide a subject whose rows
        # fell outside it (#149).
        cap = dsar.EXPORT_SECTION_CAP
        truncated = {
            "transactions": False,
            "moderation": False,
            "events": False,
            "outbox": False,
            "proactive": False,
            "usage": False,
            "traces": False,
            "retrievals": False,
            "patterns": False,
            "inbox": False,
        }

        transactions = self.repo.list_transactions(user_id, tenant_id=None, limit=cap)
        truncated["transactions"] = len(transactions) >= cap

        moderation_rows = self.repo.list_moderation(cap, tenant_id=None)
        truncated["moderation"] = len(moderation_rows) >= cap
        moderation = [
            log for log in moderation_rows if log.get("reporter_id") == user_id
        ]

        # Events carry no user_id column: attribution is the same predicate
        # erase uses — a row is the subject's when it sits in one of the
        # subject's conversations **or** its payload names them as ``user_id``.
        # Asking once selects session-less ``billing.*`` rows too, and a row
        # that matches both sides still comes back exactly once (#151).
        events = self.repo.list_events(owner_id=user_id, limit=cap)
        truncated["events"] = len(events) >= cap

        # Ownership, not reference: only rows whose payload names the subject
        # as its user. Referential rows stay out (see ``exemptions``), and
        # delivered rows are named there too (#149).
        outbox_rows = self.repo.list_outbox_events(limit=cap)
        truncated["outbox"] = len(outbox_rows) >= cap
        outbox = [
            row
            for row in outbox_rows
            if (row.get("payload") or {}).get("user_id") == user_id
        ]

        subscription = self.repo.get_subscription(user_id, tenant_id=None)
        subscriptions = [subscription] if subscription else []

        proactive = []
        for character in self.repo.list_characters():
            rows = self.repo.list_proactive(character["id"], limit=cap)
            truncated["proactive"] = truncated["proactive"] or len(rows) >= cap
            proactive.extend(row for row in rows if row.get("user_id") == user_id)

        # Like moderation and outbox, the usage window is taken before the
        # owner filter so a cut window reports itself in ``truncated`` rather
        # than masquerading as an empty ledger (#149).
        usage_rows = self.repo.list_usage_records(limit=cap)
        truncated["usage"] = len(usage_rows) >= cap
        usage = [row for row in usage_rows if row.get("user_id") == user_id]

        # Traces are owned by the subject when they carry their user id or
        # belong to one of their conversations; referential rows stay out.
        conversation_ids = {row["id"] for row in conversations}
        trace_rows = self.repo.list_turn_traces(limit=cap)
        truncated["traces"] = len(trace_rows) >= cap
        traces = [
            row
            for row in trace_rows
            if row.get("user_id") == user_id
            or row.get("conversation_id") in conversation_ids
        ]

        retrieval_rows = self.repo.list_turn_retrievals(limit=cap)
        truncated["retrievals"] = len(retrieval_rows) >= cap
        retrievals = [
            row
            for row in retrieval_rows
            if row.get("user_id") == user_id
            or row.get("conversation_id") in conversation_ids
        ]

        pattern_rows = self.repo.list_memory_patterns(user_id=user_id, limit=cap)
        truncated["patterns"] = len(pattern_rows) >= cap
        patterns = pattern_rows

        inbox_page = self.repo.list_inbox_items(
            tenant_id=current_tenant(), user_id=user_id, limit=cap
        )
        inbox = inbox_page.get("items") or []
        truncated["inbox"] = len(inbox) >= cap

        return {
            "generated_at": now,
            "user_id": user_id,
            "version": __version__,
            "memories": memories,
            "conversations": conversations,
            "relationships": relationships,
            "transactions": transactions,
            "moderation": moderation,
            "events": events,
            "outbox": outbox,
            "subscriptions": subscriptions,
            "proactive": proactive,
            "usage": usage,
            "traces": traces,
            "retrievals": retrievals,
            "patterns": patterns,
            "inbox": inbox,
            "truncated": truncated,
            "exemptions": dsar.export_exemptions(),
        }

    def dsar_erase(self, user_id: str) -> Dict[str, Any]:
        """Hard-delete every piece of stored data about one user (GDPR art. 17).

        Tombstones are the normal delete; this is erasure. Surviving records:
        the ``dsar.erased`` marker (``user_id`` + counts) and operator-only
        ``auth.session.issued`` rows; neither carries message text.
        """

        self._require_dsar_access(user_id)
        erased = self.repo.hard_delete_user_data(
            user_id,
            marker={
                "type": "dsar.erased",
                "payload": {"user_id": user_id},
                "session_id": None,
                "created_at": self.now(),
            },
        )
        return {"erased": erased}

    # ------------------------------------------------------------ relationships
    def _relationship(self, character_id: str, user_id: str) -> Dict[str, Any]:
        relationship = self.repo.get_relationship(character_id, user_id)
        if relationship is None:
            relationship = {
                "character_id": character_id,
                "user_id": user_id,
                "affinity": 0.0,
                "level": 0,
                "interactions": 0,
                "last_interaction_at": None,
            }
            self.repo.save_relationship(relationship)
        return relationship

    def _touch_relationship(
        self, character_id: str, user_id: str, now: float
    ) -> Dict[str, Any]:
        relationship = self._relationship(character_id, user_id)
        relationship["affinity"] = min(1.0, float(relationship["affinity"]) + 0.01)
        relationship["interactions"] = int(relationship["interactions"]) + 1
        relationship["level"] = min(5, int(relationship["affinity"] * 5))
        relationship["last_interaction_at"] = now
        self.repo.save_relationship(relationship)
        return relationship

    def get_relationship(
        self, character_id: str, user_id: str = "keeper"
    ) -> Dict[str, Any]:
        self._require_character(character_id)
        return self._relationship(character_id, user_id)

    # -------------------------------------------------------------- proactivity
    def decide_proactive(
        self, payload: Dict[str, Any], *, now: Optional[float] = None
    ) -> Dict[str, Any]:
        now = self.now() if now is None else now
        raw_candidates = payload.get("candidates") or []
        if not isinstance(raw_candidates, list) or len(raw_candidates) > 100:
            raise ApiError(
                400,
                "bad_request",
                "candidates must be a list of at most 100 items",
            )

        def number(raw: Dict[str, Any], key: str, default: float) -> float:
            value = raw.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ApiError(400, "bad_request", f"{key} must be a number")
            return float(value)

        candidates = []
        for raw in raw_candidates:
            if not isinstance(raw, dict):
                raise ApiError(400, "bad_request", "candidate items must be objects")
            candidates.append(
                Candidate(
                    kind=str(raw.get("kind") or "check_in")[:40],
                    relationship_gain=number(raw, "relationship_gain", 0.0),
                    event_value=number(raw, "event_value", 0.0),
                    interruption_cost=number(raw, "interruption_cost", 0.0),
                    cost=number(raw, "cost", 0.0),
                    scheduled_at=number(raw, "scheduled_at", now),
                )
            )

        state = payload.get("state") or {}
        if not isinstance(state, dict):
            raise ApiError(400, "bad_request", "state must be an object")
        quiet = state.get("quiet") or [22, 8]
        if not isinstance(quiet, list) or len(quiet) != 2:
            raise ApiError(400, "bad_request", "quiet must be [start_hour, end_hour]")
        try:
            quiet_hours = (int(quiet[0]), int(quiet[1]))
            max_per_day = int(state.get("max_per_day", 2))
            sent_today = int(state.get("sent_today", 0))
            min_gap = float(state.get("min_gap", 4 * 3600))
            last_sent_at = state.get("last_sent_at")
            if last_sent_at is not None:
                last_sent_at = float(last_sent_at)
            tz_offset = float(state.get("tz_offset_hours", 0.0))
            threshold = float(state.get("threshold", 0.0))
        except (TypeError, ValueError):
            raise ApiError(400, "bad_request", "state contains invalid numbers")

        selected = select_proactive(
            candidates,
            now,
            max_per_day=max_per_day,
            sent_today=sent_today,
            min_gap=min_gap,
            last_sent_at=last_sent_at,
            quiet=quiet_hours,
            tz_offset_hours=tz_offset,
            opt_in=bool(state.get("opt_in", True)),
            threshold=threshold,
        )

        result = {
            "selected": [asdict(candidate) for candidate in selected],
            "utilities": [
                {"kind": candidate.kind, "utility": candidate_utility(candidate)}
                for candidate in candidates
            ],
        }

        character_id = payload.get("character_id")
        user_id = payload.get("user_id")
        if character_id and current_principal():
            self._require_character(str(character_id))

        inbox_payload: Optional[Dict[str, Any]] = None
        if character_id and user_id:
            self._require_inbox_access(str(user_id))
            if selected:
                # Validate every caller-supplied field before the decision row
                # is written, so a bad title/body/memory_ids cannot leave a
                # history entry without the item it promised.
                kind = str(selected[0].kind or "check_in")
                title = optional_str(payload, "title", max_length=MAX_INBOX_TITLE)
                body = optional_str(payload, "body", max_length=MAX_INBOX_BODY)
                memory_ids = payload.get("memory_ids") or []
                if not isinstance(memory_ids, list) or not all(
                    isinstance(item, str) for item in memory_ids
                ):
                    raise ApiError(
                        400, "bad_request", "memory_ids must be a list of strings"
                    )
                if len(memory_ids) > MAX_INBOX_MEMORY_IDS:
                    raise ApiError(
                        400,
                        "bad_request",
                        f"memory_ids is capped at {MAX_INBOX_MEMORY_IDS} items",
                    )
                character = self.repo.get_character(
                    str(character_id), tenant_id=current_tenant()
                )
                name = (
                    PersonaSpec.from_card(character["card"]).name
                    if character
                    else "Your companion"
                )
                default_title, default_body = default_copy(kind, name)
                inbox_payload = {
                    "tenant_id": current_tenant(),
                    "user_id": str(user_id),
                    "character_id": str(character_id),
                    "kind": kind,
                    "title": title or default_title,
                    "body": body if body is not None else default_body,
                    "memory_ids": memory_ids,
                    "state": "unread",
                    "created_at": now,
                }

        # Durable adapters commit the decision, the item, and the audit event
        # together; InMemory keeps the same ordering without a rollback journal.
        with self.repo.transaction():
            if character_id and user_id:
                decision_event_id = "pro_" + uuid.uuid4().hex[:16]
                self.repo.append_proactive(
                    {
                        "id": decision_event_id,
                        "character_id": character_id,
                        "user_id": user_id,
                        "kind": "decision",
                        "payload": {"candidates": len(candidates)},
                        "decision": result,
                        "created_at": now,
                    }
                )
                if inbox_payload is not None:
                    inbox_item = self.repo.save_inbox_item(
                        {**inbox_payload, "decision_id": decision_event_id}
                    )
                    self._append_inbox_event(
                        inbox_item,
                        "create",
                        "inbox.item_created",
                        inbox_decision_id(
                            "create", inbox_item["id"], "unread"
                        ),
                    )
                    result["inbox_item"] = public_inbox_item(
                        inbox_item, now=now
                    )
        return result

    def list_proactive(self, character_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        self._require_character(character_id)
        return self.repo.list_proactive(character_id, limit)

    # -------------------------------------------------------------------- inbox
    def _inbox_user(self, payload: Optional[Dict[str, Any]] = None) -> str:
        principal = current_principal()
        mode = str(principal.get("mode") or "") if principal else ""
        subject = principal.get("sub") if principal else None
        # A signed session names its own owner. The open/local/static modes are
        # operator or development identities, not a person's inbox, so they
        # default to the same ``keeper`` as conversations and messages.
        if (
            subject
            and mode not in ("open", "local", "static")
            and str(subject) not in ("", "anonymous")
        ):
            return str(subject)
        if payload is not None and payload.get("user_id"):
            return str(payload["user_id"])
        return "keeper"

    def _require_inbox_access(self, user_id: str) -> None:
        principal = current_principal()
        if not principal:
            return
        roles = principal.get("roles") or []
        if "admin" in roles or principal.get("mode") == "static":
            return
        if not (self.token or self.auth_secret):
            return
        if str(principal.get("sub") or "") == str(user_id):
            return
        raise Forbidden("inbox access is limited to the account owner or an admin")

    def _inbox_item(self, item_id: str) -> Dict[str, Any]:
        item = self.repo.get_inbox_item(str(item_id), tenant_id=current_tenant())
        if item is None:
            raise ApiError(404, "not_found", "inbox item not found")
        self._require_inbox_access(str(item.get("user_id") or ""))
        character_id = str(item.get("character_id") or "")
        if character_id:
            try:
                self._require_character(character_id)
            except ApiError:
                # A removed character must not strand an actionable item: mark
                # it and keep it readable/dismissible instead of hiding it.
                if item.get("state") != "character_unavailable":
                    updated = self.repo.update_inbox_item(
                        item["id"],
                        current_tenant(),
                        {"state": "character_unavailable", "snoozed_until": None},
                    )
                    item = updated or item
        return item

    @staticmethod
    def _require_convertible(item: Dict[str, Any]) -> None:
        if item.get("state") == "character_unavailable":
            raise ApiError(
                409,
                "character_unavailable",
                "the inbox item's character is no longer available",
            )

    def _append_inbox_event(
        self,
        item: Dict[str, Any],
        action: str,
        event_type: str,
        decision_id: str,
    ) -> None:
        owner = str(item.get("user_id") or "keeper")
        self.metrics.inc(
            "lares_inbox_transitions_total",
            labels={"state": str(item.get("state") or "unread")},
        )
        self._append_event(
            event_type,
            {
                "user_id": owner,
                "actor": str(current_principal().get("sub") or "operator"),
                "item_id": item.get("id"),
                "decision_id": decision_id,
                "input_hash": inbox_input_hash(item),
                "state": item.get("state"),
                "character_id": item.get("character_id"),
                "conversation_id": item.get("converted_conversation_id"),
                "policy": "inbox-lifecycle",
                "policy_version": "1",
                "action": action,
            },
        )

    def list_inbox(
        self,
        payload: Optional[Dict[str, Any]] = None,
        *,
        state: Optional[str] = None,
        cursor: Optional[str] = None,
        limit: int = 50,
    ) -> Dict[str, Any]:
        payload = payload or {}
        user_id = str(payload.get("user_id") or self._inbox_user())
        self._require_inbox_access(user_id)
        limit = max(0, min(int(limit), MAX_INBOX_ITEMS))
        if state is not None and state not in (
            "unread",
            "read",
            "dismissed",
            "snoozed",
            "converted",
            "character_unavailable",
        ):
            raise ApiError(400, "bad_request", "invalid inbox state")
        self.repo.release_snoozed_inbox_items(
            current_tenant(), user_id, self.now()
        )
        page = self.repo.list_inbox_items(
            tenant_id=current_tenant(),
            user_id=user_id,
            state=state,
            cursor=cursor,
            limit=limit,
        )
        now = self.now()
        items = [
            public_inbox_item(item, now=now) for item in page.get("items") or []
        ]
        unread = self.repo.count_inbox_items(
            tenant_id=current_tenant(), user_id=user_id, state="unread"
        )
        return {
            "items": items,
            "count": len(items),
            "unread": unread,
            "next_cursor": page.get("next_cursor"),
        }

    def read_inbox_item(self, item_id: str) -> Dict[str, Any]:
        item = self._inbox_item(item_id)
        if item.get("state") == "read":
            return {"item": public_inbox_item(item, now=self.now()), "changed": False}
        if item.get("state") != "unread":
            raise ApiError(
                409,
                "invalid_state",
                "only an unread item can be marked read",
            )
        now = self.now()
        updated = self.repo.update_inbox_item(
            item["id"], current_tenant(), {"state": "read", "read_at": now}
        )
        if updated is None:  # pragma: no cover - item existed above
            raise ApiError(404, "not_found", "inbox item not found")
        self._append_inbox_event(
            updated,
            "read",
            "inbox.read",
            inbox_decision_id("read", updated["id"], updated["state"]),
        )
        return {"item": public_inbox_item(updated, now=now), "changed": True}

    def dismiss_inbox_item(self, item_id: str) -> Dict[str, Any]:
        item = self._inbox_item(item_id)
        if item.get("state") == "dismissed":
            return {
                "item": public_inbox_item(item, now=self.now()),
                "changed": False,
            }
        if item.get("state") not in (
            "unread",
            "read",
            "snoozed",
            "character_unavailable",
        ):
            raise ApiError(
                409, "invalid_state", "inbox item cannot be dismissed"
            )
        now = self.now()
        updated = self.repo.update_inbox_item(
            item["id"],
            current_tenant(),
            {
                "state": "dismissed",
                "snoozed_until": None,
                "read_at": item.get("read_at") or now,
            },
        )
        if updated is None:  # pragma: no cover
            raise ApiError(404, "not_found", "inbox item not found")
        self._append_inbox_event(
            updated,
            "dismiss",
            "inbox.dismissed",
            inbox_decision_id("dismiss", updated["id"], updated["state"]),
        )
        return {"item": public_inbox_item(updated, now=now), "changed": True}

    def snooze_inbox_item(
        self, item_id: str, payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        payload = payload or {}
        item = self._inbox_item(item_id)
        self._require_convertible(item)
        if item.get("state") not in ("unread", "read", "snoozed"):
            raise ApiError(409, "invalid_state", "inbox item cannot be snoozed")
        now = self.now()
        until = payload.get("until")
        if until is not None:
            if isinstance(until, bool) or not isinstance(until, (int, float)):
                raise ApiError(400, "bad_request", "until must be a timestamp")
            snoozed_until = float(until)
        else:
            seconds = payload.get("seconds", 3600)
            if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
                raise ApiError(400, "bad_request", "seconds must be a number")
            snoozed_until = now + float(seconds)
        if snoozed_until <= now:
            raise ApiError(400, "bad_request", "snooze must be in the future")
        if snoozed_until - now > MAX_SNOOZE_SECONDS:
            raise ApiError(
                400,
                "bad_request",
                "snooze is capped at 90 days",
            )
        updated = self.repo.update_inbox_item(
            item["id"],
            current_tenant(),
            {
                "state": "snoozed",
                "snoozed_until": snoozed_until,
                "read_at": item.get("read_at") or now,
            },
        )
        if updated is None:  # pragma: no cover
            raise ApiError(404, "not_found", "inbox item not found")
        self._append_inbox_event(
            updated,
            "snooze",
            "inbox.snoozed",
            inbox_decision_id("snooze", updated["id"], updated["state"]),
        )
        return {"item": public_inbox_item(updated, now=now), "changed": True}

    def convert_inbox_item(self, item_id: str) -> Dict[str, Any]:
        item = self._inbox_item(item_id)
        self._require_convertible(item)
        if item.get("state") == "converted" and item.get(
            "converted_conversation_id"
        ):
            conversation_id = str(item["converted_conversation_id"])
            conversation = self.repo.get_conversation(
                conversation_id, tenant_id=current_tenant()
            )
            if conversation is not None:
                return {
                    "item": public_inbox_item(item, now=self.now()),
                    "conversation": self._conversation_summary(conversation),
                    "created": False,
                }
        now = self.now()
        conversation = {
            "id": "conv_" + uuid.uuid4().hex[:12],
            "character_id": str(item["character_id"]),
            "user_id": str(item["user_id"]),
            "branch_id": "main",
            "parent_id": None,
            "turn": 0,
            "created_at": now,
            "tenant_id": current_tenant(),
        }
        try:
            converted = self.repo.convert_inbox_item(
                item["id"], current_tenant(), conversation, now
            )
        except Conflict as error:
            raise ApiError(409, "invalid_state", str(error))
        if converted is None:
            raise ApiError(404, "not_found", "inbox item not found")
        if converted.get("created"):
            self._append_inbox_event(
                converted["item"],
                "convert",
                "inbox.converted",
                inbox_decision_id(
                    "convert", converted["item"]["id"], "converted"
                ),
            )
        conversation = converted.get("conversation") or self.repo.get_conversation(
            str(converted["item"].get("converted_conversation_id") or ""),
            tenant_id=current_tenant(),
        )
        if conversation is None:
            raise ApiError(
                409,
                "conversation_missing",
                "the converted conversation is no longer available",
            )
        return {
            "item": public_inbox_item(converted["item"], now=now),
            "conversation": self._conversation_summary(conversation),
            "created": bool(converted.get("created")),
        }

    # -------------------------------------------------------------------- auth
    def create_session(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.auth_secret:
            raise ApiError(400, "auth_not_configured", "session auth is not configured")

        principal = current_principal()
        mode = str(principal.get("mode") or "")
        principal_roles = principal.get("roles") or []
        privileged = "admin" in principal_roles or mode == "static"
        requested_user = optional_str(payload, "user_id", max_length=MAX_USER_ID)
        requested_tenant = optional_str(payload, "tenant_id", max_length=64)

        if not principal or mode == "open":
            # Unauthenticated callers may only get the default tenant and the
            # anonymous subject; anything else would be a forged claim.
            if requested_tenant not in (None, "default"):
                raise ApiError(
                    403,
                    "forbidden",
                    "anonymous sessions are limited to the default tenant",
                )
            if requested_user not in (None, "anonymous"):
                raise ApiError(
                    403,
                    "forbidden",
                    "anonymous sessions cannot choose another user_id",
                )
            user_id = "anonymous"
            tenant_id = "default"
        else:
            user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
            tenant_id = requested_tenant or "default"
            if not privileged:
                if tenant_id != current_tenant():
                    raise ApiError(
                        403,
                        "forbidden",
                        "session tenant must match the caller's tenant",
                    )
                if user_id != str(principal.get("sub") or ""):
                    raise ApiError(
                        403,
                        "forbidden",
                        "session user_id must match the caller's subject",
                    )

        ttl = require_int(
            payload, "ttl", minimum=60, maximum=30 * 86400, default=24 * 3600
        )
        raw_roles = payload.get("roles") or ["member"]
        if isinstance(raw_roles, str):
            raw_roles = [raw_roles]
        if not isinstance(raw_roles, list) or not raw_roles or len(raw_roles) > 5:
            raise ApiError(
                400, "bad_request", "roles must be a non-empty list of at most 5"
            )
        roles = []
        for role in raw_roles:
            if not isinstance(role, str):
                raise ApiError(400, "bad_request", "roles must be strings")
            roles.append(ensure_allowed(role, ROLES, "role"))
        if "admin" in roles and "admin" not in principal_roles:
            raise ApiError(
                403,
                "forbidden",
                "admin role requires an authenticated admin principal",
            )
        token, expires_at = sign_session(
            user_id,
            self.auth_secret,
            ttl=ttl,
            tenant_id=tenant_id,
            roles=roles,
        )
        if privileged:
            # Cross-tenant issuance is explicit operator behaviour, never
            # silent; ``subject_user_id`` avoids the DSAR erase payload key.
            self._append_event(
                "auth.session.issued",
                {
                    "actor_sub": principal.get("sub"),
                    "actor_mode": mode,
                    "actor_roles": list(principal_roles),
                    "subject_user_id": user_id,
                    "target_tenant": tenant_id,
                    "roles": list(roles),
                },
            )
        return {
            "token": token,
            "token_type": "Bearer",
            "user_id": user_id,
            "tenant_id": tenant_id,
            "roles": roles,
            "expires_at": expires_at,
        }

    # ------------------------------------------------------------------ billing
    def create_subscription(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        plan = ensure_allowed(
            require_str(payload, "plan", max_length=20), PLANS, "plan"
        )
        now = self.now()
        days = require_int(
            payload, "duration_days", minimum=1, maximum=3650, default=30
        )
        tenant_id = current_tenant()
        subscription = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": plan,
            "status": "active" if plan != "free" else "free",
            "expires_at": None if plan == "free" else now + days * 86400,
            "updated_at": now,
        }
        self.repo.save_subscription(subscription)

        transaction = {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "sku": f"plan.{plan}",
            "amount": PLANS[plan],
            "currency": "USD",
            "provider": optional_str(payload, "provider", max_length=40)
            or "internal",
            "status": "succeeded",
            "created_at": now,
        }
        self.repo.append_transaction(transaction)
        self._append_event(
            "billing.subscribed", {"user_id": user_id, "plan": plan}
        )
        return {"subscription": subscription, "transaction": transaction}

    def buy_coins(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        amount = require_number(payload, "amount", minimum=0.01, maximum=10000)
        sku = optional_str(payload, "sku", max_length=80) or "coins"
        currency = (optional_str(payload, "currency", max_length=3) or "USD").upper()
        provider = optional_str(payload, "provider", max_length=40) or "internal"

        transaction = {
            "tenant_id": current_tenant(),
            "user_id": user_id,
            "sku": sku,
            "amount": amount,
            "currency": currency,
            "provider": provider,
            "status": "succeeded",
            "created_at": self.now(),
        }
        self.repo.append_transaction(transaction)
        self._append_event(
            "billing.coins", {"user_id": user_id, "amount": amount}
        )
        return {"transaction": transaction}

    def get_billing(self, user_id: str) -> Dict[str, Any]:
        tenant_id = current_tenant()
        subscription = self.repo.get_subscription(
            user_id, tenant_id=tenant_id
        ) or {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "plan": "free",
            "status": "free",
            "expires_at": None,
            "updated_at": None,
        }
        return {
            "subscription": subscription,
            "transactions": self.repo.list_transactions(
                user_id, tenant_id=tenant_id, limit=50
            ),
        }

    def handle_payment_webhook(
        self,
        provider: str,
        raw_body: bytes,
        headers: Dict[str, str],
        *,
        now: Optional[float] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        if provider != "stripe":
            raise ApiError(404, "not_found", "unknown webhook provider")
        if not self.stripe_webhook_secret:
            raise ApiError(
                400,
                "webhook_not_configured",
                "Stripe webhook secret is not configured",
            )
        header = (
            headers.get("Stripe-Signature")
            or headers.get("stripe-signature")
            or ""
        )
        event = verify_stripe_signature(
            raw_body,
            header,
            self.stripe_webhook_secret,
            tolerance=self.webhook_tolerance,
            now=now,
        )
        result = handle_stripe_event(event, self.repo, now=now)
        self._append_event(
            "billing.webhook",
            {
                "provider": "stripe",
                "event_id": result.get("event_id"),
                "type": result.get("type"),
                "duplicate": result.get("duplicate", False),
            },
        )
        return 200, result

    # --------------------------------------------------------------- moderation
    def report(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        content_type = ensure_allowed(
            require_str(payload, "content_type", max_length=30),
            {"message", "user", "character", "profile"},
            "content_type",
        )
        raw_labels = payload.get("labels") or []
        if not isinstance(raw_labels, list) or len(raw_labels) > 20:
            raise ApiError(
                400, "bad_request", "labels must be a list of at most 20 items"
            )
        labels = [str(label)[:100] for label in raw_labels]
        log = {
            "id": "mod_" + uuid.uuid4().hex[:16],
            "tenant_id": current_tenant(),
            "content_type": content_type,
            "content_id": optional_str(payload, "content_id", max_length=200),
            "action": "report",
            "labels": labels,
            "reporter_id": optional_str(
                payload, "reporter_id", max_length=MAX_USER_ID
            ),
            "reason": optional_str(payload, "reason", max_length=MAX_REASON),
            "created_at": self.now(),
        }
        self.repo.append_moderation(log)
        return {"id": log["id"], "status": "received"}

    def block(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        user_id = require_str(payload, "user_id", max_length=MAX_USER_ID)
        target_id = require_str(payload, "target_id", max_length=MAX_USER_ID)
        tenant_id = current_tenant()
        self.repo.add_block(user_id, target_id, tenant_id=tenant_id)
        self.repo.append_moderation(
            {
                "tenant_id": tenant_id,
                "content_type": "user",
                "content_id": target_id,
                "action": "block",
                "labels": [],
                "reporter_id": user_id,
                "reason": optional_str(payload, "reason", max_length=MAX_REASON),
                "created_at": self.now(),
            }
        )
        return {"blocked": True, "user_id": user_id, "target_id": target_id}

    def list_moderation(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self.repo.list_moderation(limit, tenant_id=current_tenant())

    # ------------------------------------------------------------------- events
    def list_events(
        self, session_id: Optional[str] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        return self.repo.list_events(session_id, limit)

    def _append_event(
        self,
        event_type: str,
        payload: Dict[str, Any],
        *,
        session_id: Optional[str] = None,
    ) -> None:
        self.repo.append_event(
            {
                "type": event_type,
                "payload": payload,
                "session_id": session_id,
                "created_at": self.now(),
            }
        )

    # -------------------------------------------------------------------- meta
    def health(self) -> Dict[str, Any]:
        stats = self.repo.stats()
        return {
            "status": "ok",
            "version": __version__,
            "auth": bool(self.token or self.auth_secret),
            "gateway": self._engine_name(),
            **stats,
        }

    def readiness(self) -> Dict[str, Any]:
        try:
            stats = self.repo.stats()
        except Exception as error:  # pragma: no cover - defensive
            raise ApiError(503, "not_ready", f"repository check failed: {error}")
        return {
            "status": "ready",
            "version": __version__,
            "checks": {"repository": "ok"},
            "stats": stats,
        }

    @staticmethod
    def openapi() -> Dict[str, Any]:
        from importlib.resources import files

        return json.loads(
            files("lares").joinpath("openapi.json").read_text(encoding="utf-8")
        )

    # ----------------------------------------------------------------- routing
    def dispatch(
        self,
        method: str,
        path: str,
        body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        headers = headers or {}
        body = body or {}
        parsed = urlparse(path)
        parts = [part for part in parsed.path.split("/") if part]
        query = parse_qs(parsed.query)

        principal_token = None
        try:
            if parsed.path == "/v1/auth/session":
                if headers.get("Authorization") or headers.get("authorization"):
                    principal = authenticate(
                        headers,
                        static_token=self.token,
                        auth_secret=self.auth_secret,
                        oidc_verifier=self.oidc_verifier,
                    )
                else:
                    principal = {
                        "sub": "anonymous",
                        "mode": "open",
                        "tenant_id": "default",
                        "roles": ["member"],
                    }
            elif parts in (["health"], ["ready"], ["metrics"], ["openapi.json"]):
                principal = {
                    "sub": "anonymous",
                    "mode": "open",
                    "tenant_id": "default",
                    "roles": ["member"],
                }
            else:
                principal = authenticate(
                    headers,
                    static_token=self.token,
                    auth_secret=self.auth_secret,
                    oidc_verifier=self.oidc_verifier,
                )
                if principal is None:
                    principal = {
                        "sub": "local",
                        "mode": "local",
                        "tenant_id": "default",
                        "roles": ["admin"],
                    }
            principal_token = set_principal(principal)

            if method == "GET" and parts == ["health"]:
                return 200, self.health()

            if method == "GET" and parts == ["ready"]:
                return 200, self.readiness()

            if method == "GET" and parts == ["openapi.json"]:
                return 200, self.openapi()

            if parts[:1] != ["v1"]:
                raise ApiError(404, "not_found", "route not found")

            if method == "POST" and parts == ["v1", "auth", "session"]:
                return 201, self.create_session(body)

            if method == "GET" and parts == ["v1", "auth", "me"]:
                return 200, dict(current_principal())

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "turns"]
                and parts[3] == "trace"
            ):
                return 200, self.get_turn_trace(parts[2])

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "turns"]
                and parts[3] == "retrieval"
            ):
                return 200, self.get_turn_retrieval(parts[2])

            if method == "GET" and parts == ["v1", "admin", "stats"]:
                require_role("admin")
                return 200, {
                    "tenant_id": current_tenant(),
                    "principal": dict(current_principal()),
                    "stats": self.repo.stats(),
                }

            if method == "GET" and parts == ["v1", "characters"]:
                items, next_cursor = paginate(
                    self.list_characters(),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="characters",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "characters"]:
                return 201, self.create_character(body)

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "characters"]:
                return 200, self.get_character(parts[2])

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "characters"]
                and parts[3] == "memories"
            ):
                branch = query.get("branch", [None])[0]
                include_all = query.get("status", [""])[0] == "all"
                items, next_cursor = paginate(
                    self.list_memories(
                        parts[2], branch=branch, include_all=include_all
                    ),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="memories",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "GET" and parts == ["v1", "conversations"]:
                character_id = query.get("character_id", [None])[0]
                items, next_cursor = paginate(
                    self.list_conversations(character_id),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="conversations",
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "conversations"]:
                return 201, self.create_conversation(body)

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "conversations"]:
                return 200, self.get_conversation(parts[2])

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "messages"
            ):
                items, next_cursor = paginate(
                    self.list_messages(parts[2]),
                    limit=self._query_int(query, "limit", 50),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="messages",
                    value_key=lambda message: (
                        float(message.get("sequence", 0)),
                        str(message.get("id")),
                    ),
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "messages"
            ):
                return 200, self.post_message(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "regenerate"
            ):
                return 200, self.regenerate(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "branch"
            ):
                return 201, self.branch_conversation(parts[2], body)

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "conversations"]
                and parts[3] == "rollback"
            ):
                return 200, self.rollback_conversation(parts[2], body)

            if method == "POST" and parts == ["v1", "memories", "forget-topic", "preview"]:
                return 200, self.preview_forget_topic(body)

            if method == "POST" and parts == ["v1", "memories", "forget-topic"]:
                return 200, self.forget_topic(body)

            if method == "POST" and parts == ["v1", "memories", "undo"]:
                return 200, self.undo_memories(body)

            if method == "GET" and parts == ["v1", "memories", "do-not-remember"]:
                return 200, self.list_do_not_remember(
                    limit=self._query_int(query, "limit", MAX_DO_NOT_REMEMBER)
                )

            if method == "POST" and parts == ["v1", "memories", "do-not-remember"]:
                return 201, self.create_do_not_remember(body)

            if (
                method == "DELETE"
                and len(parts) == 4
                and parts[:3] == ["v1", "memories", "do-not-remember"]
            ):
                return 200, self.delete_do_not_remember(parts[3])

            if method == "POST" and parts == ["v1", "memories", "bulk", "preview"]:
                return 200, self.preview_bulk_memories(body)

            if method in ("POST", "PATCH") and parts == ["v1", "memories", "bulk"]:
                return 200, self.bulk_memories(body)

            if method == "PATCH" and len(parts) == 3 and parts[:2] == ["v1", "memories"]:
                return 200, self.correct_memory(parts[2], body)

            if method == "DELETE" and len(parts) == 3 and parts[:2] == ["v1", "memories"]:
                return 200, self.delete_memory(parts[2])

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "memories"]
                and parts[3] in ("pin", "unpin")
            ):
                return 200, self.pin_memory(parts[2], pinned=parts[3] == "pin")

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:2] == ["v1", "dsar"]
                and parts[3] == "export"
            ):
                return 200, self.dsar_export(parts[2])

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "dsar"]
                and parts[3] == "erase"
            ):
                return 200, self.dsar_erase(parts[2])

            if (
                method == "POST"
                and parts[:2] == ["v1", "maintenance"]
                and parts[2:] == ["run"]
            ):
                require_role("admin")
                return 200, self.run_maintenance()

            if (
                method == "POST"
                and parts[:2] == ["v1", "maintenance"]
                and parts[2:] == ["schedule"]
            ):
                require_role("admin")
                interval = body.get("recurring_interval")
                if interval is not None:
                    interval = float(interval)
                return 202, self.schedule_maintenance(
                    delay=float(body.get("delay") or 0.0),
                    recurring_interval=interval,
                )

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "relationships"]:
                user_id = query.get("user_id", ["keeper"])[0]
                return 200, self.get_relationship(parts[2], user_id)

            if method == "POST" and parts == ["v1", "proactive", "decide"]:
                return 200, self.decide_proactive(body)

            if method == "GET" and parts == ["v1", "proactive"]:
                character_id = query.get("character_id", [""])[0]
                if not character_id:
                    raise ApiError(400, "bad_request", "character_id is required")
                items, next_cursor = paginate(
                    self.list_proactive(character_id, limit=1000),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="proactive",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "GET" and parts == ["v1", "inbox"]:
                return 200, self.list_inbox(
                    {
                        "user_id": query.get("user_id", [None])[0],
                    },
                    state=query.get("state", [None])[0],
                    cursor=query.get("cursor", [None])[0],
                    limit=self._query_int(query, "limit", 20),
                )

            if method == "GET" and len(parts) == 3 and parts[:2] == ["v1", "inbox"]:
                item = self._inbox_item(parts[2])
                return 200, {"item": public_inbox_item(item, now=self.now())}

            if (
                method == "POST"
                and len(parts) == 4
                and parts[:2] == ["v1", "inbox"]
            ):
                action = parts[3]
                if action == "read":
                    return 200, self.read_inbox_item(parts[2])
                if action == "dismiss":
                    return 200, self.dismiss_inbox_item(parts[2])
                if action == "snooze":
                    return 200, self.snooze_inbox_item(parts[2], body)
                if action == "convert":
                    return 200, self.convert_inbox_item(parts[2])

            if method == "GET" and parts == ["v1", "events"]:
                session_id = query.get("session_id", [None])[0]
                if session_id:
                    self._require_conversation(session_id)
                else:
                    require_role("admin")
                events = self.list_events(session_id, 1000)
                if session_id is None and str(
                    current_principal().get("mode") or ""
                ) not in ("static", "local"):
                    # Issuance audit can name any tenant's subject; keep that
                    # event class operator-only until events grow a tenant
                    # column (schema change is a separate follow-up, #19).
                    events = [
                        event
                        for event in events
                        if event.get("type") != "auth.session.issued"
                    ]
                items, next_cursor = paginate(
                    events,
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="events",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            if method == "POST" and parts == ["v1", "billing", "subscribe"]:
                return 201, self.create_subscription(body)

            if method == "POST" and parts == ["v1", "billing", "coins"]:
                return 201, self.buy_coins(body)

            if (
                method == "GET"
                and len(parts) == 4
                and parts[:3] == ["v1", "billing", "subscription"]
            ):
                return 200, self.get_billing(parts[3])

            if method == "POST" and parts == ["v1", "moderation", "report"]:
                return 201, self.report(body)

            if method == "POST" and parts == ["v1", "moderation", "block"]:
                return 201, self.block(body)

            if method == "GET" and parts == ["v1", "moderation", "logs"]:
                require_role("admin")
                items, next_cursor = paginate(
                    self.list_moderation(1000),
                    limit=self._query_int(query, "limit", 20),
                    cursor=query.get("cursor", [None])[0],
                    sort_key="moderation",
                    reverse=True,
                )
                return 200, {"items": items, "next_cursor": next_cursor}

            raise ApiError(404, "not_found", "route not found")

        except LaresError as error:
            return error.status, error.to_payload()
        except Exception as error:  # pragma: no cover - defensive boundary
            return 500, {"error": {"code": "internal_error", "message": str(error)}}
        finally:
            if principal_token is not None:
                reset_principal(principal_token)
