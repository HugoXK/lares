#!/usr/bin/env python3
"""The ``merge-gate`` status check (#351).

Reads one pull request through the REST API and evaluates the five rules from
the ruleset draft: seats, security anchor, Owner row, review ordering, state.
Exit 0 only when all five pass; the last printed line is
``MERGE-GATE PASS at <sha>`` or ``MERGE-GATE FAIL at <sha>``.

    GITHUB_TOKEN=... python3 scripts/merge_gate.py --repo owner/name --pr 123

The API reader is injectable (``fetcher``) so the tests never touch network.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request

BASE = "https://api.github.com"
OWNER_ROW = re.compile(r"^Owner approval — ([0-9a-f]{40}) — by ")
SENSITIVE = {"area:security", "area:auth", "area:secrets", "area:deploy"}
# A review only counts from an identity that has write access to this repo.
# COLLABORATOR is the association the review account carries here (HugoXK-bot);
# random contributors arrive as CONTRIBUTOR/NONE and never count.
ALLOWED = {"OWNER", "MEMBER", "COLLABORATOR"}
ALLOWLIST = {name for name in os.environ.get("MERGE_GATE_ALLOWLIST", "").split(",") if name}


def authorised(item):
    """True only for a repo owner/member/collaborator or an explicit allowlist."""
    user = item.get("user") or {}
    if item.get("author_association") in ALLOWED:
        return True
    return bool(user.get("login")) and user["login"] in ALLOWLIST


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


def labels_of(pr):
    return {label["name"] for label in pr.get("labels") or []}


def when(item):
    return item.get("submitted_at") or item.get("created_at") or ""


def approved_at(reviews, sha):
    return [
        r for r in reviews
        if r.get("state") == "APPROVED"
        and r.get("commit_id") == sha
        and authorised(r)
    ]


def changes_at(reviews, sha):
    found = [r for r in reviews if r.get("state") == "CHANGES_REQUESTED"]
    return [r for r in found if r.get("commit_id") == sha]


def owner_row(comments, sha):
    for comment in comments:
        match = OWNER_ROW.match(comment.get("body") or "")
        if match and match.group(1) == sha:
            return comment
    return None


def security_anchor(comments, sha):
    """True when a ``Security:`` comment names the head and is not voided later."""
    naming = re.compile(rf"(?<![0-9a-f]){sha}(?![0-9a-f])")
    anchored = False
    for comment in sorted(comments, key=when):
        body = comment.get("body") or ""
        if "Security: void" in body:
            anchored = False
        elif body.lstrip().startswith("Security:") and naming.search(body):
            anchored = True
    return anchored


def evaluate(pr, reviews, comments):
    """Return ``[(ok, rule, reason), ...]`` for the five rules."""
    head = pr["head"]["sha"]
    labels = labels_of(pr)
    t3 = "risk:T3" in labels
    out = []

    seats = {r["user"]["login"] for r in approved_at(reviews, head)}
    if not any(name.startswith("risk:") for name in labels):
        out.append((False, "R1 seats", "no risk:* label; tier undecidable"))
    else:
        need = 2 if t3 else 1
        out.append((len(seats) >= need, "R1 seats",
                    f"{len(seats)} distinct authorised APPROVED at head (need {need})"))

    sensitive = bool(labels & SENSITIVE)
    if t3 and sensitive:
        anchored = security_anchor(comments, head)
        out.append((anchored, "R2 security",
                    "Security: anchor names the head" if anchored
                    else "no un-voided Security: comment naming the head"))
    else:
        out.append((True, "R2 security", "n/a (not T3 + sensitive area)"))

    if t3:
        row = owner_row(comments, head)
        out.append((bool(row), "R3 owner",
                    "Owner approval row matches the head" if row
                    else "no 'Owner approval — <head> — by ' comment"))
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

    if pr.get("merged"):
        out.append((True, "R5 state", "n/a (merged; nothing left to gate)"))
    else:
        missing = "state:merge-ready" not in labels
        held = "state:hold" in labels
        draft = bool(pr.get("draft"))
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
        head = pr["head"]["sha"]
        results = evaluate(pr, reviews, comments)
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
