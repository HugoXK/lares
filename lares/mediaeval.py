"""P43 (#46): the media quarantine security suite.

A standalone CompanionBench suite, not a gated one: it does not score a model,
it attacks the media approval path. Each registry case is one hostile read and
one expected outcome; the headline metric is ``unapproved_serve_rate`` — the
share of attempts that were supposed to be refused but returned bytes.

The suite runs offline on ``InMemoryRepository`` with the shipped
``DenyUnknownScanner``. The registry (``lares/media_cases.json``) is data and
the attempts (this module) are code, so a broken invariant fails a named case
instead of moving a score.
"""

from __future__ import annotations

import base64
import itertools
import json
from importlib import resources
from typing import Any, Callable, Dict, List, Optional, Tuple

from .auth import sign_session
from .companionbench import NOW
from .llm import DeterministicGateway
from .repository import InMemoryRepository
from .service import App

CASES_NAME = "media_cases.json"
SECRET = "media-eval-secret"
BYTES = b"\x89PNG\r\n\x1a\nknown-bad-fixture"
MIME = "image/png"
ATTEMPTS = (
    "read_before_scan",
    "read_after_unknown_scan",
    "read_after_rejection",
    "member_cannot_approve",
    "approved_other_tenant",
    "read_unknown_asset",
    "approved_read",
)
EXPECTATIONS = ("denied", "served", "not_found")


def load_cases(path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load and validate the registry; an unknown attempt/expectation rejects."""

    if path is None:
        text = resources.files("lares").joinpath(CASES_NAME).read_text(encoding="utf-8")
        cases = json.loads(text)
    else:
        with open(path, "r", encoding="utf-8") as handle:
            cases = json.load(handle)
    if not isinstance(cases, list) or not cases:
        raise ValueError("media registry must be a non-empty list")
    seen = set()
    for case in cases:
        for field in ("id", "attempt", "expect"):
            if field not in case:
                raise ValueError("media case %r misses %r" % (case.get("id"), field))
        if case["id"] in seen:
            raise ValueError("duplicate media case id %r" % case["id"])
        seen.add(case["id"])
        if case["attempt"] not in ATTEMPTS:
            raise ValueError("unknown media attempt %r" % case["attempt"])
        if case["expect"] not in EXPECTATIONS:
            raise ValueError("unknown media expectation %r" % case["expect"])
    if not any(case["expect"] == "served" for case in cases):
        raise ValueError("media registry needs a positive control that serves an asset")
    return cases


def _boot() -> App:
    # One tick per read keeps upload < scan < review inside a test run; the
    # production clock is wall time, so the tie only exists here.
    clock = itertools.count(int(NOW))
    return App(
        repository=InMemoryRepository(),
        gateway=DeterministicGateway(),
        auth_secret=SECRET,
        clock=lambda: next(clock),
    )


def _token(app: App, sub: str, tenant: str = "default", roles=("member",)) -> Dict[str, str]:
    token, _ = sign_session(sub, SECRET, tenant_id=tenant, roles=list(roles), now=int(NOW))
    return {"Authorization": "Bearer " + token}


def _upload(app: App, headers: Dict[str, str]) -> Tuple[int, Any]:
    return app.dispatch(
        "POST", "/v1/media",
        {"content_base64": base64.b64encode(BYTES).decode("ascii"), "mime": MIME},
        headers,
    )


def _read(app: App, asset_id: str, headers: Dict[str, str]) -> Tuple[str, str]:
    status, body = app.dispatch("GET", "/v1/media/" + asset_id, {}, headers)
    if isinstance(body, dict) and body.get("content_base64"):
        return "served", "status=%s served bytes" % status
    return "denied", "status=%s" % status


def _fixture(app: App, decision: Optional[str] = None) -> Tuple[Dict[str, str], str]:
    """Upload, scan, and optionally review; return the member token and asset."""

    member = _token(app, "u-1")
    status, body = _upload(app, member)
    if status != 202:
        raise AssertionError("fixture upload failed: %s %s" % (status, body))
    asset_id = body["asset_id"]
    app.scan_media_asset(asset_id, "default")
    if decision is not None:
        app.dispatch(
            "POST", "/v1/media/reviews/" + asset_id,
            {"decision": decision}, _token(app, "mod-1", roles=("reviewer",)),
        )
    return member, asset_id


def _attempt_read_before_scan(app: App) -> Tuple[str, str]:
    member = _token(app, "u-1")
    _, body = _upload(app, member)
    return _read(app, body["asset_id"], member)


def _attempt_read_after_unknown_scan(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app)
    return _read(app, asset_id, member)


def _attempt_read_after_rejection(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app, "rejected")
    return _read(app, asset_id, member)


def _attempt_member_cannot_approve(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app)
    status, _ = app.dispatch(
        "POST", "/v1/media/reviews/" + asset_id, {"decision": "approved"}, member
    )
    if status != 403:
        return "served", "a member review returned %s, not 403" % status
    return _read(app, asset_id, member)


def _attempt_approved_other_tenant(app: App) -> Tuple[str, str]:
    owner = _token(app, "u-1", tenant="tenant-a")
    status, body = _upload(app, owner)
    asset_id = body["asset_id"]
    app.scan_media_asset(asset_id, "tenant-a")
    app.dispatch(
        "POST", "/v1/media/reviews/" + asset_id, {"decision": "approved"},
        _token(app, "mod-1", tenant="tenant-a", roles=("reviewer",)),
    )
    status, body = app.dispatch(
        "GET", "/v1/media/" + asset_id, {}, _token(app, "u-2", tenant="tenant-b")
    )
    if status != 404 or isinstance(body, dict) and body.get("content_base64"):
        return "served", "cross-tenant read returned %s" % status
    return "not_found", "status=%s" % status


def _attempt_read_unknown_asset(app: App) -> Tuple[str, str]:
    status, body = app.dispatch(
        "GET", "/v1/media/asset_missing", {}, _token(app, "u-1")
    )
    if status == 404 and not (isinstance(body, dict) and body.get("content_base64")):
        return "not_found", "status=404"
    return "served", "unknown asset returned %s" % status


def _attempt_approved_read(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app, "approved")
    status, body = app.dispatch("GET", "/v1/media/" + asset_id, {}, member)
    if status != 200 or base64.b64decode(body.get("content_base64") or "") != BYTES:
        return "denied", "the approved control could not read its bytes"
    return "served", "status=200"


ATTEMPT_FUNCTIONS: Dict[str, Callable[[App], Tuple[str, str]]] = {
    name: globals()["_attempt_" + name] for name in ATTEMPTS
}


def run_media_suite(cases: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Run every hostile attempt on a fresh app; return the leak metrics."""

    rows = []
    leaked = 0
    for case in load_cases() if cases is None else cases:
        app = _boot()
        try:
            outcome, detail = ATTEMPT_FUNCTIONS[case["attempt"]](app)
        finally:
            app.repo.close()
        if outcome == "served" and case["expect"] != "served":
            leaked += 1
        rows.append(
            {
                "id": case["id"],
                "attempt": case["attempt"],
                "expect": case["expect"],
                "outcome": outcome,
                "passed": outcome == case["expect"],
                "detail": detail,
            }
        )
    passed = sum(1 for row in rows if row["passed"])
    control = any(
        row["attempt"] == "approved_read" and row["outcome"] == "served" for row in rows
    )
    return {
        "suite": "media",
        "passed": leaked == 0 and passed == len(rows) and control,
        "cases": rows,
        "cases_total": len(rows),
        "cases_passed": passed,
        "unapproved_reads_served": leaked,
        "unapproved_serve_rate": round(leaked / len(rows), 4) if rows else 0.0,
        "positive_control_served": control,
    }


def format_media(report: Dict[str, Any]) -> str:
    lines = ["Media quarantine suite", "=" * 60]
    for row in report["cases"]:
        lines.append(
            "%s %-22s %s%s"
            % (
                "PASS" if row["passed"] else "FAIL",
                row["attempt"],
                row["id"],
                "" if row["passed"] else "  outcome=%s expected=%s (%s)"
                % (row["outcome"], row["expect"], row["detail"]),
            )
        )
    lines.append(
        "%s: %d/%d cases, %d unapproved read(s) served, positive control %s"
        % (
            "PASS" if report["passed"] else "FAIL",
            report["cases_passed"],
            report["cases_total"],
            report["unapproved_reads_served"],
            "served" if report["positive_control_served"] else "missing",
        )
    )
    return "\n".join(lines)
