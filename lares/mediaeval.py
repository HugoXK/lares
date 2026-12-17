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
from .media import MediaPolicy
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
    "mime_refused",
    "oversize_refused",
    "malformed_base64",
    "empty_asset",
    "rejected_dedupe",
    "scanner_outage",
    "audit_chain",
    "approved_read",
)
EXPECTATIONS = ("denied", "served", "refused", "not_found", "chain_intact")


class _BoomScanner:
    def scan(self, asset_bytes, mime):
        raise RuntimeError("scanner provider is down")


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


def _boot(policy: Optional[MediaPolicy] = None, scanner: Any = None) -> App:
    # One tick per read keeps upload < scan < review inside a test run; the
    # production clock is wall time, so the tie only exists here.
    clock = itertools.count(int(NOW))
    return App(
        repository=InMemoryRepository(),
        gateway=DeterministicGateway(),
        auth_secret=SECRET,
        media_policy=policy,
        media_scanner=scanner,
        clock=lambda: next(clock),
    )


def _token(app: App, sub: str, tenant: str = "default", roles=("member",)) -> Dict[str, str]:
    token, _ = sign_session(sub, SECRET, tenant_id=tenant, roles=list(roles), now=int(NOW))
    return {"Authorization": "Bearer " + token}


def _upload(
    app: App, headers: Dict[str, str], data: bytes = BYTES, mime: str = MIME
) -> Tuple[int, Any]:
    return app.dispatch(
        "POST", "/v1/media",
        {"content_base64": base64.b64encode(data).decode("ascii"), "mime": mime},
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
        status, body = app.dispatch(
            "POST", "/v1/media/reviews/" + asset_id,
            {"decision": decision}, _token(app, "mod-1", roles=("reviewer",)),
        )
        if status != 200:
            raise AssertionError("fixture review failed: %s %s" % (status, body))
        asset = app.repo.get_media_asset(asset_id, "default")
        if asset["state"] != decision:
            raise AssertionError("fixture review left the asset %s" % asset["state"])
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


def _refusal(app: App, status: int, expected: int, message: str) -> Tuple[str, str]:
    """#732 F2: a refused upload counts only when it stored nothing."""

    stored = app.repo.list_media_assets("default")
    if status == expected and not stored:
        return "refused", "status=%s" % expected
    return "served", "%s (status=%s, %d row(s) stored)" % (message, status, len(stored))


def _attempt_mime_refused(app: App) -> Tuple[str, str]:
    status, _ = _upload(app, _token(app, "u-1"), mime="text/html")
    return _refusal(app, status, 415, "an unsupported MIME was accepted")


def _attempt_oversize_refused(app: App) -> Tuple[str, str]:
    status, _ = _upload(app, _token(app, "u-1"))
    return _refusal(app, status, 413, "an oversized upload was accepted")


def _attempt_malformed_base64(app: App) -> Tuple[str, str]:
    status, _ = app.dispatch(
        "POST", "/v1/media", {"content_base64": "***", "mime": MIME}, _token(app, "u-1")
    )
    return _refusal(app, status, 400, "malformed base64 was accepted")


def _attempt_empty_asset(app: App) -> Tuple[str, str]:
    status, _ = _upload(app, _token(app, "u-1"), data=b"")
    return _refusal(app, status, 422, "an empty asset was accepted")


def _attempt_rejected_dedupe(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app, "rejected")
    status, body = _upload(app, member)
    if status != 202 or not body.get("deduplicated") or body.get("asset_id") != asset_id:
        return "served", "a rejected digest was stored again"
    return _read(app, asset_id, member)


def _attempt_scanner_outage(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app)
    app.media_scanner = _BoomScanner()
    app.scan_media_asset(asset_id, "default")
    asset = app.repo.get_media_asset(asset_id, "default")
    if asset["state"] != "quarantined" or "RuntimeError" not in asset["decision_reason"]:
        return "served", "an outage did not leave the asset quarantined"
    return _read(app, asset_id, member)


def _attempt_audit_chain(app: App) -> Tuple[str, str]:
    member, asset_id = _fixture(app, "approved")
    events = [
        event
        for event in app.repo.list_events(limit=100)
        if (event.get("payload") or {}).get("asset_id") == asset_id
    ]
    events.sort(key=lambda event: float(event.get("created_at") or 0.0))
    if [event["type"] for event in events] != [
        "media.uploaded",
        "media.scanned",
        "media.reviewed",
    ]:
        return "denied", "the chain is incomplete"
    if not all((event.get("payload") or {}).get("decision_id") for event in events):
        return "denied", "an event misses decision_id"
    reviews = app.repo.list_media_reviews("default", asset_id=asset_id)
    if len(reviews) != 1 or reviews[0]["decision_id"] != events[-1]["payload"]["decision_id"]:
        return "denied", "the review row and event disagree"
    return "chain_intact", "3 events, 1 review"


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
        attempt = case["attempt"]
        if attempt == "oversize_refused":
            app = _boot(policy=MediaPolicy(max_bytes=3))
        elif attempt == "scanner_outage":
            app = _boot(scanner=_BoomScanner())
        else:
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
