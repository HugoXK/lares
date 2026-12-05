#!/usr/bin/env python3
"""The ``merge-gate`` status check (#351).

Reads one pull request through the REST API and evaluates the five rules from
the ruleset draft: seats, security anchor, Owner row, review ordering, state.
Exit 0 only when all five pass; the last printed line is
``MERGE-GATE PASS at <sha>`` or ``MERGE-GATE FAIL at <sha>``.

    GITHUB_TOKEN=... python3 scripts/merge_gate.py --repo owner/name --pr 123

The API reader is injectable (``fetcher``) so the tests never touch network.
Every payload the rules read is validated first: a missing or unparseable
required field is a FAIL, never a silently skipped item.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import urllib.request

BASE = "https://api.github.com"
SHA = re.compile(r"^[0-9a-f]{40}$")
OWNER_ROW = re.compile(r"^Owner approval — ([0-9a-f]{40}) — by ")
# Only an explicit clearance clears a sensitive area. "Security: BLOCKED",
# "Security: reviewed …" and every other phrasing stay FAIL.
SECURITY_CLEAR = re.compile(r"^Security:\s*(?:no blocker|CLEAR)\b", re.IGNORECASE)
SENSITIVE = {"area:security", "area:auth", "area:secrets", "area:deploy"}
# A review only counts from an identity that has write access to this repo.
# COLLABORATOR is the association the review account carries here (HugoXK-bot);
# random contributors arrive as CONTRIBUTOR/NONE and never count.
ALLOWED = {"OWNER", "MEMBER", "COLLABORATOR"}
ALLOWLIST = {name for name in os.environ.get("MERGE_GATE_ALLOWLIST", "").split(",") if name}
# The Owner row is stricter than a review: the repo owner, or an explicitly
# named Chief/Owner login. A member with write access cannot write it.
OWNER_LOGINS = {
    name for name in os.environ.get("MERGE_GATE_OWNER_LOGINS", "").split(",") if name
}
# The documented risk labels, matched case-sensitively. Anything else is an
# undecidable tier, not a T1/T2 default.
RISK_TIERS = {"risk:T1": 1, "risk:T2": 1, "risk:T3": 2}


def authorised(item):
    """True only for a repo owner/member/collaborator or an explicit allowlist."""
    user = item.get("user") or {}
    if item.get("author_association") in ALLOWED:
        return True
    return bool(user.get("login")) and user["login"] in ALLOWLIST


def owner_authorised(item):
    """The Owner row is written by the repo owner or a named Owner/Chief login."""
    login = str((item.get("user") or {}).get("login") or "")
    if item.get("author_association") == "OWNER":
        return True
    return bool(login) and login in OWNER_LOGINS


def http_json(url, token):
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "lares-merge-gate",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response), response.headers.get("Link", "")


def rest_fetcher(token):
    """A function ``path -> payload`` that follows ``Link: rel="next"``."""

    def fetch(path):
        url = f"{BASE}{path}?per_page=100"
        payload, link = http_json(url, token)
        if not isinstance(payload, list):
            return payload
        items = list(payload)
        while 'rel="next"' in link:
            url = link.split("<", 1)[1].split(">", 1)[0]
            payload, link = http_json(url, token)
            items.extend(payload)
        return items

    return fetch


def collect(fetch, repo, number):
    """The three payloads every rule reads."""
    return (
        fetch(f"/repos/{repo}/pulls/{number}"),
        fetch(f"/repos/{repo}/pulls/{number}/reviews"),
        fetch(f"/repos/{repo}/issues/{number}/comments"),
    )


def _text(item, key, where):
    value = item.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: missing {key}")
    return value


def _sha(item, key, where):
    value = _text(item, key, where)
    if not SHA.fullmatch(value):
        raise ValueError(f"{where}: {key} is not a full 40-hex commit sha")
    return value


def _stamp(item, where):
    value = item.get("submitted_at") or item.get("created_at")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: missing submitted_at/created_at")
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{where}: unparseable timestamp {value!r}") from exc


def _login(item, where):
    user = item.get("user")
    if not isinstance(user, dict):
        raise ValueError(f"{where}: missing user")
    if not isinstance(user.get("login"), str) or not user["login"].strip():
        raise ValueError(f"{where}: missing user.login")
    return user["login"]


def validate(pr, reviews, comments):
    """Fail closed on a payload the rules cannot read, before any rule runs."""
    if not isinstance(pr, dict):
        raise ValueError("pull request payload is not an object")
    head = pr.get("head")
    if not isinstance(head, dict):
        raise ValueError("pull request: missing head")
    _sha(head, "sha", "pull request head")
    labels = pr.get("labels")
    if not isinstance(labels, list):
        raise ValueError("pull request: missing labels")
    for index, label in enumerate(labels):
        if not isinstance(label, dict):
            raise ValueError(f"label[{index}]: not an object")
        if not isinstance(label.get("name"), str) or not label["name"].strip():
            raise ValueError(f"label[{index}]: missing name")
    for key in ("draft", "merged"):
        if not isinstance(pr.get(key), bool):
            raise ValueError(f"pull request: {key} is not a boolean")
    if not isinstance(reviews, list):
        raise ValueError("reviews payload is not a list")
    for index, item in enumerate(reviews):
        where = f"review[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        _text(item, "state", where)
        _sha(item, "commit_id", where)
        _stamp(item, where)
        _login(item, where)
    if not isinstance(comments, list):
        raise ValueError("comments payload is not a list")
    for index, item in enumerate(comments):
        where = f"comment[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        _text(item, "body", where)
        _stamp(item, where)
        _login(item, where)


def labels_of(pr):
    return {label["name"] for label in pr.get("labels") or []}


def when(item):
    return _stamp(item, "item")


def tier_of(labels):
    """The single documented risk tier, or ``None`` when it is undecidable."""
    risk = sorted(name for name in labels if name.startswith("risk:"))
    if len(risk) != 1 or risk[0] not in RISK_TIERS:
        return None, risk
    return risk[0], risk


def approved_at(reviews, sha):
    return [
        r for r in reviews
        if r.get("state") == "APPROVED"
        and r.get("commit_id") == sha
        and authorised(r)
    ]


def changes_at(reviews, sha):
    """Only an authorised reviewer can pin a PR red."""
    return [
        r for r in reviews
        if r.get("state") == "CHANGES_REQUESTED"
        and r.get("commit_id") == sha
        and authorised(r)
    ]


def owner_row(comments, sha):
    for comment in comments:
        if not authorised(comment) or not owner_authorised(comment):
            continue
        match = OWNER_ROW.match(comment.get("body") or "")
        if match and match.group(1) == sha:
            return comment
    return None


def security_anchor(comments, sha):
    """True only for an explicit, un-voided clearance from an authorised account.

    Every ``Security:`` comment that names the head sets the state: a clearance
    form sets it true, a veto (``BLOCKED``), an unknown phrasing or
    ``Security: void`` sets it false. A comment about another sha is ignored.
    """
    naming = re.compile(rf"(?<![0-9a-f]){sha}(?![0-9a-f])")
    anchored = False
    for comment in sorted(comments, key=when):
        if not authorised(comment):
            continue
        body = (comment.get("body") or "").strip()
        if not body.startswith("Security:"):
            continue
        if "Security: void" in body:
            anchored = False
            continue
        if not naming.search(body):
            continue
        anchored = bool(SECURITY_CLEAR.match(body))
    return anchored


def evaluate(pr, reviews, comments):
    """Return ``[(ok, rule, reason), ...]`` for the five rules."""
    validate(pr, reviews, comments)
    head = pr["head"]["sha"]
    labels = labels_of(pr)
    tier, risk = tier_of(labels)
    t3 = tier == "risk:T3"
    out = []

    if tier is None:
        detail = ", ".join(risk) if risk else "no risk:* label"
        out.append((False, "R1 seats", f"tier undecidable ({detail})"))
    else:
        need = RISK_TIERS[tier]
        seats = {r["user"]["login"] for r in approved_at(reviews, head)}
        out.append((len(seats) >= need, "R1 seats",
                    f"{len(seats)} distinct authorised APPROVED at head (need {need})"))

    sensitive = bool(labels & SENSITIVE)
    if t3 and sensitive:
        anchored = security_anchor(comments, head)
        out.append((anchored, "R2 security",
                    "explicit Security: clearance at the head" if anchored
                    else "no explicit, un-voided Security: clearance at the head"))
    else:
        out.append((True, "R2 security", "n/a (not T3 + sensitive area)"))

    if t3:
        row = owner_row(comments, head)
        out.append((bool(row), "R3 owner",
                    "Owner row at the head from the repo owner" if row
                    else "no 'Owner approval — <head> — by ' comment from the Owner"))
    else:
        out.append((True, "R3 owner", "n/a (not risk:T3)"))

    changes = changes_at(reviews, head)
    approvals = approved_at(reviews, head)
    if changes and approvals:
        newest = max(when(r) for r in approvals)
        fresh = [r for r in changes if when(r) > newest]
        out.append((not fresh, "R4 ordering",
                    f"{len(fresh)} CHANGES_REQUESTED after the newest approval"
                    if fresh else "no change request after the newest approval"))
    elif changes:
        out.append((False, "R4 ordering",
                    f"{len(changes)} CHANGES_REQUESTED at head with no approval"))
    else:
        out.append((True, "R4 ordering", "no CHANGES_REQUESTED at head"))

    if pr["merged"]:
        out.append((True, "R5 state", "n/a (merged; nothing left to gate)"))
    else:
        missing = "state:merge-ready" not in labels
        held = "state:hold" in labels
        draft = pr["draft"]
        ok = not (draft or missing or held)
        reason = "draft" if draft else ""
        reason += ("; missing state:merge-ready" if missing else "")
        reason += ("; state:hold" if held else "")
        out.append((ok, "R5 state", reason or "ready, not held, not draft"))
    return out


def main(argv=None, fetcher=None):
    parser = argparse.ArgumentParser(description="Evaluate the five merge-gate rules.")
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--pr", required=True, type=int)
    args = parser.parse_args(argv)
    fetch = fetcher or rest_fetcher(os.environ["GITHUB_TOKEN"])
    try:
        pr, reviews, comments = collect(fetch, args.repo, args.pr)
        results = evaluate(pr, reviews, comments)
        head = pr["head"]["sha"]
    except ValueError as exc:
        print(f"FAIL R0 input: {exc}")
        print("MERGE-GATE FAIL at unknown (invalid payload)")
        return 1
    except Exception as exc:  # noqa: BLE001 - a gate must fail closed
        print(f"FAIL R0 api: {type(exc).__name__}: {exc}")
        print(f"MERGE-GATE FAIL at unknown ({type(exc).__name__})")
        return 1
    for ok, rule, reason in results:
        print(f"{'PASS' if ok else 'FAIL'} {rule}: {reason}")
    passed = all(ok for ok, _, _ in results)
    print(f"MERGE-GATE {'PASS' if passed else 'FAIL'} at {head}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
