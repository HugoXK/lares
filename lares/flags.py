"""The registry of flags an operator may flip without a deploy (#67).

A configuration value that lives in ``Config`` is read once, at startup: changing
one is a deploy, which is the thing the card asked to avoid. A flag in this
registry is declared in code — so it has a default, a description and an owner —
and its *value* is an override row an operator can write while the process keeps
running.

The split matters for a second reason: because the names are code, a misspelled
flag cannot be stored. ``GET /v1/admin/flags`` lists exactly this registry, and
``POST /v1/admin/flags/<unknown>`` answers 404 instead of creating a flag that
nothing reads.
"""

from typing import Any, Dict, Mapping, Optional

#: Flag name -> default value and the behaviour the flag actually changes.
#: Every entry here must name a branch that exists in the code; a flag whose only
#: reader is a test is a rewrite wearing a flag's clothes.
FEATURE_FLAGS: Dict[str, Dict[str, Any]] = {
    "webhooks.delivery": {
        "default": True,
        "description": (
            "Fan stored events out to webhook endpoints. Turning this off keeps "
            "every audit row and only stops the delivery rows, which is the "
            "lever an operator reaches for when a subscriber is down and the "
            "queue must not grow."
        ),
    },
}


def known(name: str) -> bool:
    return name in FEATURE_FLAGS


def default_for(name: str) -> bool:
    return bool(FEATURE_FLAGS[name]["default"])


def describe() -> Dict[str, Dict[str, Any]]:
    """A copy of the registry, so a caller cannot mutate the process's copy."""

    return {
        name: {
            "default": bool(spec["default"]),
            "description": str(spec["description"]),
        }
        for name, spec in FEATURE_FLAGS.items()
    }


def resolve(name: str, override: Optional[Mapping[str, Any]]) -> bool:
    """The value in force: the stored override, else the registry default.

    An unknown ``name`` raises rather than defaulting to ``False``. A silently
    false flag reads exactly like a flag an operator deliberately turned off, so
    a typo would be indistinguishable from a decision.
    """

    if name not in FEATURE_FLAGS:
        raise KeyError(name)
    if override is None:
        return default_for(name)
    return bool(override.get("enabled", default_for(name)))
