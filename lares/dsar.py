"""The DSAR inventory: one table-driven source of truth for erase and export.

The runtime table list is **not** here. The tests enumerate tables from the
adapters (SQLite ``sqlite_master``; Postgres ``information_schema`` when a DSN
is set) and compare that enumeration against this inventory, so adding a table
turns the guard red instead of silently escaping both sides.

This module only records the judgement about each table: which ``erased``
counter proves the erase covers it, which export section carries it, and why a
side is missing. Data changes here are the reviewable unit.
"""

from typing import Any, Dict, Iterable, List, Optional

# #53: a named constant so the webhook event catalog can discover this emitter
# without a second literal in the delivery code.
DSAR_EVENT_TYPE = "dsar.erased"

# table -> key in ``hard_delete_user_data``'s ``erased`` result.
ERASE_COVERED: Dict[str, str] = {
    "memories": "memories",
    "memory_embeddings": "embeddings",
    "conversations": "conversations",
    "messages": "messages",
    # #33 P30a: a scene belongs to its conversation and a membership to its
    # scene; erase selects both through the conversation ids it removes.
    "scenes": "scenes",
    "scene_members": "scene_members",
    "relationships": "relationships",
    # #29: one erase counter covers the state row and its deltas.
    "relationship_events": "relationships",
    "transactions": "transactions",
    "moderation_logs": "moderation",
    "blocks": "blocks",
    "subscriptions": "subscriptions",
    "proactive_events": "proactive",
    "events": "events",
    "idempotency_keys": "idempotency",
    "outbox": "outbox",
    "outbox_consumers": "outbox",
    "usage_records": "usage",
    "jobs": "jobs",
    "turn_traces": "traces",
    "turn_records": "turn_records",
    "turn_retrievals": "retrievals",
    "proactive_prefs": "proactive_prefs",
    "proactive_deliveries": "proactive_deliveries",
    # #710: an inbox row is the subject's own delivery state over a proactive
    # decision, selected by user_id, so the erase removes it like the prefs.
    "inbox_items": "inbox_items",
    # #34 / P31a: a ledger row records a judgement about one subject, so it
    # belongs to the proactive erase class. ``proactive_outcomes`` carries no
    # user column of its own: it is keyed by ``decision_id`` and is erased
    # through the decision that owns it (see the erase subquery in
    # ``repository.erase_user_data``).
    "proactive_decisions": "proactive",
    "proactive_outcomes": "proactive",
    "webhook_events": "webhook_events",
    # #53: deliveries made for the subject's events are selected by the same
    # event ownership predicate and deleted with those events.
    "webhook_deliveries": "webhook_deliveries",
    "write_decisions": "write_decisions",
    "episodes": "episodes",
    "episode_memories": "episode_memories",
    "memory_patterns": "patterns",
    # P52 (#55): a pending tool approval can quote the memory it proposes, so
    # it carries the subject's words even before any relic exists.
    "memory_approvals": "approvals",
    # #462: the erase statement removes the subject's own grants and every
    # grant pointing at a relic it deletes, before the relic goes.
    # #464: export lists them too, as ids and directions rather than text: a
    # grant is a permission, and the relic it points at is already under
    # ``memories``.
    "memory_shares": "shares",
    # #625 P07c-1: the shared SSE replay window holds reply frames for a turn.
    # Selection is through the erased conversation ids (``turn_id`` starts with
    # ``<conversation>:``), so an erase removes the bytes, not just the lookup.
    "stream_frames": "stream_frames",
    # #46: the asset row holds the bytes and the scan evidence; deleting the
    # row deletes the media. Selection is the uploader's ``user_id``, not the
    # tenant, so a tenant's other members keep their own uploads.
    "media_assets": "media_assets",
    # #46: a decision is about the uploader's asset. Erase removes the chain
    # before the asset it points at; the reviewer is staff, not the subject.
    "media_reviews": "media_reviews",
    # #28: experiment exposure rows name a conversation and go with it.
    "persona_exposures": "conversations",
}

# table -> one-line reason it is not erased by the subject's erase.
ERASE_EXEMPTIONS: Dict[str, str] = {
    "schema_migrations": "global migration ledger; no user linkage",
    # #234: the shared rate-limit store. A bucket is a refilling counter keyed
    # by the caller's key, not a subject record; a lease is a slot reservation
    # that expires on its own.
    "rate_limit_buckets": (
        "refilling token counters over caller-chosen bucket keys; the row holds "
        "counts with no subject content, and erase has no per-subject row (#234)"
    ),
    # #67: a global operator switch. No subject owns a flag, so there is no row
    # an erase could name; deleting it would silently reset a fleet-wide setting
    # that the operator deliberately made.
    "feature_flags": (
        "global operator switches keyed by flag name; the row belongs to no "
        "subject, and its last editor is an admin, so erase has nothing to "
        "redact (#67)"
    ),
    "concurrency_leases": (
        "slot bookkeeping for concurrent requests (tenant, slot, holder, "
        "expiry); the row expires on its own and carries no subject content (#234)"
    ),
    # #508: the named single-writer lease. A row names a schedule and the
    # process that holds it; there is no user column to select on and the
    # deadline frees it, so a subject erase has nothing to remove.
    "leases": (
        "named single-writer locks (name, owner, expires_at): a process lease "
        "with no user or subject content, freed by its own deadline (#508)"
    ),
    "characters": (
        "tenant-owned persona definition; no user_id column (subject content "
        "lives in conversations/memories)"
    ),
    # #31: lore rows are card content, one row per world-info entry of a
    # character card; there is no user column to select on.
    "lore_entries": (
        "card content keyed by character_id and carrying no user_id, the same "
        "class as characters; a subject erase has no row to select (#31)"
    ),
    # #28: immutable spec history keyed by character_id; like ``characters`` it
    # carries no user column, and a subject erase selects the character, not
    # the versions derived from it.
    "persona_versions": (
        "character-owned immutable spec history; no user_id column and a "
        "subject erase has no row to select (#28)"
    ),
    "persona_experiments": (
        "character-owned immutable experiment definitions; no user_id column "
        "and a subject erase has no row to select (#28)"
    ),
    "lar_state": "per-character simulated runtime state; retained outside DSAR erase scope (ADR 0018)",
    # #27 P24a: exemplar text is keyed by character_id and carries no user_id,
    # the same class as characters/lore; a subject erase has no row to select.
    "voice_exemplars": (
        "character-owned voice examples keyed by character_id; the row carries "
        "no user column, so a subject erase has no row to select (#27 P24a)"
    ),
    # #30: a world is tenant content shared by every character in a scene, and
    # a knowledge edge is keyed by character, not by a subject; neither has a
    # user_id, so an erase has no row to select (a world section is follow-up).
    "worlds": "tenant-owned world name; no user column to erase (#30)",
    "world_facts": "world truth keyed by world_id, not by a subject (#30)",
    "character_knowledge": "per-character knows edge; no user_id to select (#30)",
    "model_prices": (
        "global effective-dated rate card keyed by model and version; no "
        "tenant, user, or subject content"
    ),
    # #47: the tamper-evident chain is retained as evidence. A row names a
    # tenant and an event, not a subject, and deleting one link makes every
    # later hash fail; the chain is designed to carry event ids and hashes,
    # never message text, so an erase has no subject content to remove here.
    "audit_ledger": (
        "append-only security evidence keyed by tenant and event, carrying ids "
        "and hashes rather than subject text; deleting one link breaks every "
        "hash that follows it (#47)"
    ),
    "api_keys": (
        "tenant-scoped credentials keyed by tenant_id, not by a subject: there "
        "is no user column to select on, and sweep must never silently disable "
        "a tenant's live keys. Revocation is an explicit admin action (#7 P05a-2)"
    ),
    # #58 / #397: the deficit round-robin balances. One row per tenant and no
    # user column: the credits decide claim *order*, so there is no subject row
    # to erase and dropping the table costs fairness, not data.
    "queue_tenants": (
        "per-tenant fairness credits (tenant_id, deficit, updated_at); one row "
        "per tenant, no user column and no subject content (#58)"
    ),
    "webhook_endpoints": (
        "tenant-scoped delivery configuration (URL, subscriptions, signing key); "
        "it has no user column, so it is not the subject's row. The deliveries "
        "that reference a subject's events are erased with those events (#53)"
    ),
}

# table -> export section that carries the subject's rows. ``conversations``
# carries each conversation's messages, so ``messages`` has no section of its
# own; the reason is recorded below.
EXPORT_SECTIONS: Dict[str, str] = {
    "memories": "memories",
    "conversations": "conversations",
    "relationships": "relationships",
    # #29: events are returned inside the relationship they belong to.
    "relationship_events": "relationships",
    "transactions": "transactions",
    "moderation_logs": "moderation",
    "events": "events",
    "outbox": "outbox",
    "subscriptions": "subscriptions",
    "proactive_events": "proactive",
    # #34 / P31a: the judgement about the subject and its outcome are the
    # subject's own data, so both ride in the same ``proactive`` section that
    # already carries the events; the outcome is returned under its decision.
    "proactive_decisions": "proactive",
    "proactive_outcomes": "proactive",
    "usage_records": "usage",
    "turn_traces": "traces",
    "turn_retrievals": "retrievals",
    "memory_patterns": "patterns",
    "memory_approvals": "approvals",
    # #464: grants over relics are listed as ids and directions, never as text;
    # the relic each one points at is already under ``memories``.
    "memory_shares": "shares",
}

# Every capped export section asks its adapter for at most this many rows;
# ``App.dsar_export`` reports the section in ``truncated`` once the adapter
# returned the full cap, because more rows may exist behind the window (#149).
EXPORT_SECTION_CAP = 1000

# table -> one-line reason it is not in the export envelope.
EXPORT_EXEMPTIONS: Dict[str, str] = {
    "messages": "nested under conversations: each conversation carries its own messages",
    # #33 P30a: a scene groups a conversation's transcript; exporting it would
    # duplicate rows the conversation section already carries.
    "scenes": (
        "scene bookkeeping (conversation, world, turn policy); its transcript is "
        "already exported under conversations (#33 P30a)"
    ),
    "scene_members": (
        "cast join rows (scene, character, role); both sides are ids the "
        "envelope already carries and the row holds no subject content "
        "(#33 P30a)"
    ),
    # P53a: the replay record derives from the messages and retrieval snapshot
    # already exported, and its prompt can quote a shared relic, so a second
    # copy would leak another person's memory (#56).
    "turn_records": (
        "derived from the exported messages and retrieval snapshot; a second "
        "copy would leak a shared relic quoted in the prompt (#56)"
    ),
    # #625: a replay frame duplicates a message the same envelope already
    # carries; exporting it again would publish the same text twice.
    "stream_frames": (
        "transient replay frames of messages the conversation section already "
        "carries; exporting them again would duplicate the same text (#625)"
    ),
    # #46: bytes are not JSON. Erase removes the asset and its decision chain;
    # a download section belongs with the media API (follow-up on the card).
    "media_assets": (
        "raw image/audio bytes and their moderation decision; erase deletes "
        "them, but the JSON envelope does not carry binary payloads (#46)"
    ),
    "media_reviews": (
        "review decisions reference the asset; the asset and its chain are "
        "erased together, and the owner reads them through the audit CLI (#46)"
    ),
    # #234: counters and lease slots carry no subject content to return.
    "rate_limit_buckets": (
        "refilling counters over caller-chosen bucket keys; nothing here is a "
        "subject record, so there is no section to export (#234)"
    ),
    "concurrency_leases": (
        "in-flight slot bookkeeping (tenant, slot, holder, expiry); it carries "
        "no subject content to return (#234)"
    ),
    # #67: an operator's switch, not a subject record. A flag names no person:
    # ``updated_by`` is an admin's id, and returning it in someone's export would
    # disclose an operator's action to a subject who is not the operator.
    "feature_flags": (
        "global operator switches (name, enabled, updated_at, updated_by); a "
        "flag belongs to no subject, and its last editor is an admin rather "
        "than the person asking for their data (#67)"
    ),
    # #508: which process holds a named loop, not what a subject said.
    "leases": (
        "named single-writer locks (name, owner, expires_at) that say which "
        "process may run a loop; nothing here belongs to a subject (#508)"
    ),
    "memory_embeddings": (
        "derived from memories; the vectors are recomputed from the exported "
        "text rather than sent as a separate record"
    ),
    # #31: entries ride inside the card JSON the character section exports.
    "lore_entries": (
        "derived from the card's character_book, which the character section "
        "already carries; a separate section would duplicate it (#31)"
    ),
    "outbox_consumers": (
        "offset rows ride on the envelope ids they consume; the outbox section "
        "already carries the subject's events"
    ),
    # #47: the ledger is security evidence, not the subject's record. The
    # events it chains are under ``events``/``moderation``; a ledger row carries
    # event ids and hashes, so there is no text to hand back here.
    "audit_ledger": (
        "append-only hash chain over security events, carrying ids and hashes; "
        "the subject's own records are the events it chains (#47)"
    ),
    "idempotency_keys": (
        "server-side idempotency cache; no repository list API (erase still "
        "clears it)"
    ),
    "blocks": (
        "erase clears blocks but the repository has no list API to enumerate "
        "them; export omits them until one exists (#120 follow-up)"
    ),
    "schema_migrations": "global migration ledger; holds no subject content",
    "proactive_prefs": (
        "per-user fatigue, mute and snooze controls: erase clears them, but they "
        "are control state rather than conversation content, so export omits "
        "them until `/v1/proactive/why` can name them (#38 P35a-3)"
    ),
    "proactive_deliveries": (
        "delivery bookkeeping (decision, channel, state, timing), not content; "
        "the envelope already returns the decision it points at (#35 P32a)"
    ),
    "inbox_items": (
        "read/dismissed/snoozed state over a proactive decision: erase clears "
        "the subject's rows, and the row carries no text of its own, so export "
        "omits it until the decision itself has a section (#710)"
    ),
    "characters": (
        "tenant-owned persona definition; no user linkage, so there is nothing "
        "to return for one subject"
    ),
    # #28: derived from the character card, not from a subject, and immutable.
    "persona_versions": (
        "immutable character-owned spec history; it has no user linkage, so "
        "there is nothing to return for one subject (#28)"
    ),
    "persona_experiments": (
        "immutable character-owned experiment definitions; no user linkage, "
        "so there is nothing to return for one subject (#28)"
    ),
    "persona_exposures": (
        "per-conversation arm assignment erased with the conversation; it "
        "carries ids and hashes, not subject content (#28)"
    ),
    # #30: world data is shared scene material, not one subject's record. No
    # world export API exists yet; `lares world show` is the follow-up.
    "worlds": "tenant-owned world name; belongs to no single subject (#30)",
    "world_facts": "world truth read by a whole scene, not one subject (#30)",
    "character_knowledge": "a character's secret edges; exporting them would leak scene secrets (#30)",
    "lar_state": "per-character simulated runtime state; retained outside DSAR export scope (ADR 0018)",
    "voice_exemplars": (
        "character-owned voice examples keyed by character_id; there is no user "
        "linkage to export for one subject (#27 P24a)"
    ),
    # #58 / #397: derived scheduling state; nothing to return for a subject.
    "queue_tenants": (
        "per-tenant deficit counters that only order claims; they hold no "
        "subject record, so there is no section to export (#58)"
    ),
    "jobs": (
        "internal durable work record: erase clears it (#174), but export does "
        "not carry a subject's queued work"
    ),
    "webhook_events": (
        "delivery bookkeeping, not content: erase replaces the payload with a "
        "stub (#120 G2) and the envelope returns no webhook rows; only "
        "provider/event_id/type/status survive for duplicate detection"
    ),
    "model_prices": (
        "global rate card; not the subject's record, so there is nothing to "
        "return for one subject"
    ),
    "api_keys": (
        "prefix, scopes and timestamps belong to a tenant, not to a subject; "
        "``key_hash`` is credential material and is never exported (exporting "
        "it would hand out a verifier). The table has no subject column (#7 P05a-2)"
    ),
    "webhook_endpoints": (
        "tenant-scoped delivery configuration, not a subject record; exporting "
        "it would return the signing key to the envelope (#53)"
    ),
    "webhook_deliveries": (
        "delivery bookkeeping for the subject's events; erase clears the rows, "
        "but the envelope has no section for per-attempt delivery records (#53)"
    ),
    "write_decisions": (
        "audit of how the pipeline judged each candidate; a written row points "
        "at the memory it decided, whose text already rides in the memories "
        "section. A rejected row has no memory but still quotes the candidate, "
        "so rows carry conversation_id/user_id and erase removes them by those "
        "keys as well as by memory (#11 P09a)"
    ),
    "episodes": (
        "derived segmentation of a conversation (ordinal, turn range, boundary "
        "reason); the timestamps and turns are recomputed from the exported "
        "messages, so there is no separate record to return (#14 P12a)"
    ),
    "episode_memories": (
        "join rows between episodes and memories; both sides are already in the "
        "envelope as ids, so the pair adds no subject content (#14 P12a)"    ),
}

# Row-level export exemptions: a deliberate omission of *some rows* of a table
# that is otherwise exported. Keys are ``<table>.<subset>`` so they can never
# collide with a table name, and they stay out of ``EXPORT_EXEMPTIONS`` so the
# table-inventory guard keeps checking exactly one entry per real table.
EXPORT_ROW_EXEMPTIONS: Dict[str, str] = {
    "outbox.published": (
        "delivered outbox rows are not returned: list_outbox_events only lists "
        "unpublished rows (published_at IS NULL), and erase still sweeps both (#149)"
    ),
}

# Erase counters that have no export section, each with the reason the data is
# still reachable (or deliberately not returned). This is the named 5-vs-13
# asymmetry: erase proves 13 counters, export emits 9 sections.
ERASE_WITHOUT_EXPORT: Dict[str, str] = {
    "webhook_events": (
        "webhook_events: erase overwrites the payload with a stub; the envelope "
        "has no section for delivery bookkeeping (#120 G2)"
    ),
    "turn_records": (
        "turn_records: derived from the exported messages and retrieval "
        "snapshot; its prompt can quote a relic the subject does not own (#56)"
    ),
    "media_assets": (
        "media_assets: erase deletes the bytes and the decision chain; the JSON "
        "envelope does not carry binary payloads (#46)"
    ),
    "media_reviews": (
        "media_reviews: erase deletes the chain with the asset; decisions are "
        "audit evidence, retrievable through ``lares audit media`` (#46)"
    ),
    "embeddings": "carried by memory_embeddings: derived from the exported memories themselves",
    "messages": "carried by conversations: every conversation embeds its messages",
    "scenes": (
        "scenes: erase clears them with the conversation they belong to; the "
        "transcript is already in the conversations section (#33 P30a)"
    ),
    "scene_members": (
        "scene_members: erase clears them with their scenes; the pair is turn "
        "routing, not part of the subject record (#33 P30a)"
    ),
    "idempotency": "idempotency_keys: server-side cache, not part of the subject record",
    "blocks": "blocks: erase clears them, but no repository list API exists yet (#120 follow-up)",
    "jobs": "jobs: erase clears them; a queued job is internal work, not part of the subject record",
    "proactive_prefs": (
        "proactive_prefs: erase clears the per-user controls; no list or export "
        "API exists yet, so there is no section to return (#38 P35a-3)"
    ),
    "proactive_deliveries": (
        "proactive_deliveries: erase clears the subject's receipts; the visible "
        "content and its decision are carried by their own sections (#35 P32a)"
    ),
    "inbox_items": (
        "inbox_items: erase clears the subject's rows by user_id; a row is "
        "read/dismissed/snoozed state over a proactive decision, and no export "
        "section returns inbox bookkeeping (#710)"
    ),
    "webhook_deliveries": (
        "webhook_deliveries: erase deletes the subject's deliveries with their "
        "events; the envelope has no delivery-attempt section (#53)"
    ),
    "write_decisions": (
        "write_decisions: erase clears them by memory, conversation and user id "
        "(a rejected row has no memory); the judgement is internal audit, not "
        "part of the subject record (#11 P09a)"
    ),
    "episodes": (
        "episodes: erase clears them with the subject's conversations; the "
        "segmentation is recomputed from the exported messages (#14 P12a)"
    ),
    "episode_memories": (
        "episode_memories: erase clears them with the episodes they belong to; "
        "the ids alone are not a subject record (#14 P12a)"    ),
    "stream_frames": (
        "stream_frames: erase removes the replay bytes with the conversation "
        "they belong to; a frame duplicates a message the envelope already "
        "carries (#625 P07c-1)"
    ),
}

# #120 G2: the one payload an erased webhook delivery keeps. It names no field,
# key, length or hash of what it replaced, and a replay is still rejected because
# the (provider, event_id) row survives.
ERASED_WEBHOOK_PAYLOAD: Dict[str, Any] = {"_erased": True, "reason": "dsar"}

# Tables that are never the subject's own record on either side.
GLOBAL_TABLES = ("schema_migrations", "characters")


def event_owner_predicate(placeholder: str, payload_user_expr: str) -> str:
    """SQL predicate that attributes an event row to the subject.

    A row belongs to the subject when it sits in one of the subject's
    conversations **or** its payload names the subject as its ``user_id``.
    Erase has always used that union (``hard_delete_user_data`` on both
    adapters); export must ask for the same rows, or a session-less
    ``billing.*`` event is deleted for the subject yet missing from the copy
    handed to them (#151). Asking in a single SELECT also means a row that
    matches both sides comes back once, not twice.

    ``placeholder`` is the adapter's parameter marker (``?`` on SQLite,
    ``%s`` on Postgres); ``payload_user_expr`` reads the payload's
    ``user_id``. The caller binds the subject id once per placeholder, in
    order.
    """

    return (
        "(session_id IN (SELECT id FROM conversations WHERE user_id = {p}) "
        "OR {payload} = {p})".format(p=placeholder, payload=payload_user_expr)
    )


def _tables(mapping: Dict[str, object]) -> set:
    return set(mapping)


def missing_erase(tables: Iterable[str]) -> List[str]:
    """Tables with neither an erase counter nor a reasoned exemption."""

    known = _tables(ERASE_COVERED) | _tables(ERASE_EXEMPTIONS)
    return sorted(set(tables) - known)


def missing_export(tables: Iterable[str]) -> List[str]:
    """Tables with neither an export section nor a reasoned exemption."""

    known = _tables(EXPORT_SECTIONS) | _tables(EXPORT_EXEMPTIONS)
    return sorted(set(tables) - known)


def unnamed_erase_keys() -> List[str]:
    """Erase counters that have no export section and no recorded reason."""

    exported = set(EXPORT_SECTIONS.values())
    return sorted(set(ERASE_COVERED.values()) - exported - _tables(ERASE_WITHOUT_EXPORT))


def export_exemptions() -> Dict[str, str]:
    """The reason map the export envelope publishes.

    Table-level exemptions come first, then the row-level ones: the envelope
    names every omission, whether it withholds a whole table or a subset of a
    table's rows (#149).
    """

    return {**EXPORT_EXEMPTIONS, **EXPORT_ROW_EXEMPTIONS}


def export_section(table: str) -> Optional[str]:
    return EXPORT_SECTIONS.get(table)


# The memory scopes a subject erase may be narrowed to (#466). Imported from
# :mod:`lares.memory` as the single source of truth; the tuple is repeated here
# only so ``dsar`` stays importable without loading the memory runtime.
def normalise_scopes(scopes: Optional[Iterable[str]]) -> Optional[List[str]]:
    """Validate and de-duplicate a scoped-erase selection.

    ``None`` keeps the whole-subject erase. A provided selection must name at
    least one scope and every name must be one the retrieval model understands;
    anything else raises ``ValueError`` before a single row is touched, so a
    typo cannot silently erase nothing (or everything).
    """

    if scopes is None:
        return None
    if isinstance(scopes, (str, bytes)):
        raise ValueError("scopes must be a sequence of scope names, not a string")
    ordered: List[str] = []
    from .memory import SCOPES

    for scope in scopes:
        if not isinstance(scope, str) or scope not in SCOPES:
            raise ValueError(
                "unknown memory scope: {!r}; expected one of {}".format(
                    scope, ", ".join(SCOPES)
                )
            )
        if scope not in ordered:
            ordered.append(scope)
    if not ordered:
        raise ValueError("scopes must name at least one memory scope")
    return ordered
