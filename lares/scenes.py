"""P30a (#33): deterministic speaker selection for a multi-character scene.

Selection is pure, so the same policy, cast and transcript pick the same
speaker after a restart. ``round_robin`` walks the cast in join order after the
most recent attributed reply, skipping a removed member and appending a later
joiner; ``user_directed`` requires an explicit cast member. An unknown policy
or an outsider is a typed 400, never a silent fallback.
"""

from typing import Any, Dict, Iterable, List, Optional

from .errors import BadRequest

SCENE_TURN_POLICIES = ("round_robin", "user_directed")


def _last_speaker(history: Iterable[Dict[str, Any]]) -> Optional[str]:
    """The character that spoke last, or ``None`` before the first reply."""

    for message in reversed(list(history)):
        if message.get("role") != "assistant":
            continue
        meta = message.get("meta") or {}
        speaker = meta.get("speaker")
        if isinstance(speaker, str) and speaker:
            return speaker
    return None


def select_speaker(
    policy: str,
    members: List[Dict[str, Any]],
    history: Iterable[Dict[str, Any]],
    requested: Optional[str] = None,
) -> str:
    """Return the character id that speaks next, or raise :class:`BadRequest`.

    ``members`` are ``scene_members`` rows; their order is the deterministic
    cast order (``joined_at`` then id, as the repository lists them).
    """

    cast = [str(member["character_id"]) for member in members]
    if not cast:
        raise BadRequest("scene has no cast")
    if policy not in SCENE_TURN_POLICIES:
        raise BadRequest(f"unknown scene turn policy {policy!r}")
    # An explicit speaker must be a member; round_robin ignores a valid one.
    wanted = str(requested).strip() if requested is not None else ""
    if wanted and wanted not in cast:
        raise BadRequest(f"character {wanted!r} is not in the scene cast")
    if policy == "user_directed":
        if not wanted:
            raise BadRequest("user_directed scene requires character_id")
        return wanted
    last = _last_speaker(history)
    start = cast.index(last) + 1 if last in cast else 0
    return cast[start % len(cast)]
