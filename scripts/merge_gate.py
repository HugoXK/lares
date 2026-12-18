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

The workflow that runs this file checks it out from the pull request's
**base commit** (``.github/workflows/merge-gate.yml``), never from the merge
ref: that commit supplies both this file and ``.github/agent/review-policy.json``,
so a pull request that edits the gate is still evaluated by a copy it cannot
edit. What the base checkout cannot close is the workflow body itself: a pull
request can keep the job name and replace the job with a step that exits 0, so
the required context reports success without this file running at all. Two
things here are about that (#550):

* ``R0 workflow`` refuses a head whose ``merge-gate.yml`` blob differs from its
  base, whatever clearance a comment claims — the definition of the required
  context is never self-authorised. Changing that file is an Owner-side act.
* ``--fence`` is the same comparison run from ``pull_request_target``
  (``.github/workflows/merge-gate-fence.yml``), where the platform supplies the
  workflow from the **base** branch: a pull request cannot edit the fence that
  inspects it, and a refusal writes a failing ``merge-gate`` status at the head
  so the merge path sees a red row instead of a green nobody earned.

What no in-repo file closes is a rewrite that leaves the required context
unreported or forges it with another name; that is the ruleset pin to
``refs/heads/main``, which is recorded in ``docs/OPERATIONS.md`` as Owner-side
rather than waived here.
The tier's seat count comes from ``review-policy.json`` at the base commit
(``MERGE_GATE_POLICY`` overrides the path); the label defaults apply when the
file is absent.

The gate's own trust root (#532) is a fixed list of four literal paths in this
file: the review policy, this script, and the two workflows that run it. A pull
request that writes any of them is R2-sensitive at every ``area:*``, so it needs
the same explicit, un-voided ``Security:`` clearance at the head as a sensitive
area does. Two of those paths - this script and the policy it reads - are not on
the clearance route at all any more (#568): a head that writes either is refused
outright by ``R0 gate script`` / ``R2 policy``. A clearance is a comment any
write-capable account can post, this pull request's own author included, so on
those two paths the clearance would be the rewrite certifying itself; they change
by a direct commit on ``main``. A ``t3Seats`` value above one is refused by
``load_policy`` unless the same file names that many reviewer logins in
``reviewers``.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

BASE = "https://api.github.com"
SHA = re.compile(r"^[0-9a-f]{40}$")
# Every workflow body that can name or run a required context, compared base
# against head as a set (#550, #561). The set is the whole directory on purpose:
# enumerating one path is how the fence itself escaped the set the fence
# protects - a T2 head could edit `merge-gate-fence.yml`, keep `merge-gate.yml`
# byte-identical, and take `PASS R0` with the refusal switched off.
GATE_WORKFLOW_DIR = ".github/workflows"
GATE_WORKFLOW = GATE_WORKFLOW_DIR + "/merge-gate.yml"
FENCE_WORKFLOW = GATE_WORKFLOW_DIR + "/merge-gate-fence.yml"
# The context the fence posts at a head that redefines that body: the same name
# the required check carries, so a failing row lands on the context whose green
# is being questioned, not on a parallel name nobody reads.
FENCE_CONTEXT = "merge-gate"
# Two documented Owner-row forms: the delegated one and the canonical §11.16 one.
OWNER_ROW = re.compile(r"^Owner approval — ([0-9a-f]{40})(?: — by | at )")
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
# undecidable tier, not a T1/T2 default. The value is the number of declared
# seats the tier needs; a base-ref policy may raise or lower it.
RISK_TIERS = {"risk:T1": 1, "risk:T2": 1, "risk:T3": 2}
# A review body states its seat ("Seat: 1 of 2 (Lares Review Lead)") and who
# wrote it ("Reviewer: HugoXK-bot"); both accounts here share one login, so the
# declared seat is what a second T3 seat is counted by.
SEAT = re.compile(r"(?im)^\s*Seat:\s*(\d+)\s+of\s+(\d+)\b")
REVIEWER = re.compile(r"(?im)^\s*Reviewer:\s*(.+?)\s*$")
# The body is the immutable half of a review: `commit_id` can move to a newer
# commit, a `Verdict: … at <sha>` line cannot.
VERDICT_AT = re.compile(r"(?im)^\s*Verdict:.*?\bat\s+([0-9a-f]{40})\b")
POLICY_DEFAULT = ".github/agent/review-policy.json"
# The gate's trust root (#532): the policy that sets its seats, the script that
# applies it, and the workflow that runs it. A pull request touching one of these
# literal paths is R2-sensitive whatever `area:*` labels it carries - a gate
# cannot certify its own rewrite, so an explicit Security clearance is required.
TRUST_ROOT = frozenset({
    ".github/agent/review-policy.json",
    "scripts/merge_gate.py",
    GATE_WORKFLOW,
    FENCE_WORKFLOW,
})
# A path under one of these is trust root too, whatever its name: the set that
# can carry a required context is the directory, not the two files that happen
# to be in it today, and a head cannot rename its way out of R2 (#561).
TRUST_ROOT_DIRS = (GATE_WORKFLOW_DIR + "/",)
# #568: the two trust-root files a pull request cannot certify for itself. #535
# put both on the clearance route and left the clearance postable by any
# write-capable account - the head's own author included - so one PR with one
# seat could rewrite the judge for every later head, or make its policy ask for
# nothing. Owner-side means the clearance route does not apply at all: a direct
# commit on ``main`` is the only way either file changes. One named reason per
# path, printed whatever comment claims a clearance.
OWNER_SIDE = (
    ("scripts/merge_gate.py", "R0 gate script", "the gate script"),
    (".github/agent/review-policy.json", "R2 policy", "the tier policy"),
)
# #535: the files endpoint truncates at 3000 entries, so a payload at the cap
# is a prefix; the gate must fail closed rather than certify what it cannot see.
MAX_FILES = 3000


class ConfigError(Exception):
    """A run that cannot start (no token), as opposed to a bad payload."""


def policy_logins(policy):
    if not policy:
        return set()
    return {login for login in policy.get("seatLogins") or [] if login}


def authorised(item, policy=None):
    """True only for a repo owner/member/collaborator or an explicit allowlist."""
    user = item.get("user") or {}
    if item.get("author_association") in ALLOWED:
        return True
    login = user.get("login")
    return bool(login) and (login in ALLOWLIST or login in policy_logins(policy))


def owner_authorised(item):
    """The Owner row is written by the repo owner or a named Owner/Chief login."""
    login = str((item.get("user") or {}).get("login") or "")
    if item.get("author_association") == "OWNER":
        return True
    return bool(login) and login in OWNER_LOGINS


def load_policy(path, required=False):
    """The base-ref review policy, or ``None`` when the repo carries none."""
    if not path:
        return None
    file = pathlib.Path(path)
    if not file.exists():
        if required:
            raise ValueError(f"policy {path}: not found")
        return None
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"policy {path}: unreadable ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"policy {path}: not a JSON object")
    if "t3Seats" in data:
        seats = data["t3Seats"]
        if isinstance(seats, bool) or not isinstance(seats, int) or seats < 1:
            raise ValueError(f"policy {path}: t3Seats must be a positive integer")
        reviewers = data.get("reviewers")
        named = (
            {login for login in reviewers if isinstance(login, str) and login.strip()}
            if isinstance(reviewers, list) else set()
        )
        if seats > 1 and seats > len(named):
            # #532: raising the T3 seat count is only sound when the same file
            # names that many reviewer logins. This counts logins; binding a seat
            # to an identity stays R1's job. One seat needs no reviewer, so a
            # one-seat policy stays valid.
            raise ValueError(
                f"policy {path}: t3Seats {seats} needs {seats} reviewer logins "
                f"in reviewers (found {len(named)})"
            )
    if "seatLogins" in data:
        logins = data["seatLogins"]
        if not isinstance(logins, list) or not all(
            isinstance(login, str) and login.strip() for login in logins
        ):
            raise ValueError(f"policy {path}: seatLogins must be a list of logins")
    return data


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
        separator = "&" if "?" in path else "?"
        url = f"{BASE}{path}{separator}per_page=100"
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


def rest_poster(token):
    """A function ``(path, payload) -> response`` for the one write the fence makes."""

    def post(path, payload):
        request = urllib.request.Request(
            f"{BASE}{path}",
            data=json.dumps(payload).encode(),
            method="POST",
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "lares-merge-gate",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    return post


def short(sha):
    """A sha prefix for a printed line; ``unknown`` never reads as a real value."""
    return sha[:12] if isinstance(sha, str) and SHA.fullmatch(sha) else "unknown"


def workflow_bodies(fetch, repo, ref):
    """``{path: git blob sha}`` for every workflow at ``ref``, or ``None``.

    The directory listing is one call, and its ``sha`` is the git blob id, which
    identifies the bytes: two sides that report the same blob id carry the same
    body, so the comparison needs no content read and cannot be truncated by the
    3000-entry files endpoint (#535). ``None`` is "cannot read the set", never
    "same as the other side": a missing directory, a 404, an entry with no id
    and a directory that lists nothing all land there, and every caller refuses
    on it, because that is the state a rewrite leaves behind.
    """
    if not isinstance(ref, str) or not SHA.fullmatch(ref):
        return None
    try:
        payload = fetch(f"/repos/{repo}/contents/{GATE_WORKFLOW_DIR}?ref={ref}")
    except urllib.error.HTTPError as exc:
        # 404 is the honest "the set is not there"; anything else is a read
        # failure and belongs to the caller, not to this comparison.
        if exc.code == 404:
            return None
        raise
    if not isinstance(payload, list):
        return None
    bodies = {}
    for item in payload:
        if not isinstance(item, dict) or item.get("type") != "file":
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.endswith((".yml", ".yaml")):
            continue
        sha = item.get("sha")
        if not isinstance(sha, str) or not sha:
            return None
        bodies[f"{GATE_WORKFLOW_DIR}/{name}"] = sha
    return bodies or None


def workflow_digest(bodies):
    """One stable digest of a whole workflow set, for the printed lines."""
    if bodies is None:
        return None
    joined = "\n".join(f"{path}:{bodies[path]}" for path in sorted(bodies))
    return hashlib.sha256(joined.encode()).hexdigest()


def gate_workflow_bodies(fetch, repo, pr):
    """``(base_bodies, head_bodies, base_sha, head_sha)`` for the workflow set."""
    pr = pr if isinstance(pr, dict) else {}
    head = (pr.get("head") or {}).get("sha") if isinstance(pr.get("head"), dict) else None
    base = (pr.get("base") or {}).get("sha") if isinstance(pr.get("base"), dict) else None
    return workflow_bodies(fetch, repo, base), workflow_bodies(fetch, repo, head), base, head


def workflow_diff(base_bodies, head_bodies):
    """Paths whose body differs, was added or was removed, sorted."""
    base_bodies = base_bodies or {}
    head_bodies = head_bodies or {}
    return sorted(path for path in set(base_bodies) | set(head_bodies)
                  if base_bodies.get(path) != head_bodies.get(path))


def _first_changed(changed, limit=5):
    shown = ", ".join(changed[:limit])
    if len(changed) > limit:
        shown += f" (+{len(changed) - limit} more)"
    return shown


def workflow_trust_row(fetch, repo, pr):
    """R0: a head that redefines any workflow body is not certifiable, ever.

    A required ``merge-gate`` context is named by the workflow body that runs
    it, so a pull request that rewrites that body can report the context green
    while this file never runs (#550, PoC #548). A ``Security:`` clearance is
    not enough to authorise that: the reply is a comment any account with write
    access can post, including the pull request's own author, so the definition
    of the gate would still be self-authorised. The gate therefore refuses a
    head whose workflow set differs from its base, and workflow files are
    changed by the Owner-side path instead (a direct commit on ``main``, or the
    ruleset pin that makes the job definition come from ``refs/heads/main``).

    The set is every ``.github/workflows/*.yml`` on purpose (#561): the fence
    that carries this refusal is itself a workflow, and comparing one path let a
    head edit the refusal out of existence while the compared path stayed
    identical.
    """
    base_bodies, head_bodies, base, head = gate_workflow_bodies(fetch, repo, pr)
    where = f"{GATE_WORKFLOW_DIR}/*.yml (base {short(base)}, head {short(head)})"
    base_digest = workflow_digest(base_bodies)
    head_digest = workflow_digest(head_bodies)
    if base_digest is None:
        return (False, "R0 workflow", f"{where}: cannot read the base workflow set — refusing")
    if head_digest is None:
        return (False, "R0 workflow",
                f"{where}: the head has no readable workflow set — refusing")
    changed = workflow_diff(base_bodies, head_bodies)
    if changed:
        return (
            False,
            "R0 workflow",
            f"{where}: {len(changed)} workflow body/bodies differ from base "
            f"({_first_changed(changed)}; base sha256 {base_digest}, head sha256 "
            f"{head_digest}) — a head cannot certify its own gate",
        )
    return (True, "R0 workflow",
            f"{where}: every workflow body identical to base (sha256 {head_digest}, "
            f"{len(head_bodies)} files)")


def collect(fetch, repo, number):
    """The five payloads every rule reads (the files list locates the trust root)."""
    pr = fetch(f"/repos/{repo}/pulls/{number}")
    head = None
    if isinstance(pr, dict) and isinstance(pr.get("head"), dict):
        candidate = pr["head"].get("sha")
        if isinstance(candidate, str) and SHA.fullmatch(candidate):
            head = candidate
    commit = fetch(f"/repos/{repo}/commits/{head}") if head else {}
    return (
        pr,
        commit,
        fetch(f"/repos/{repo}/pulls/{number}/reviews"),
        fetch(f"/repos/{repo}/issues/{number}/comments"),
        fetch(f"/repos/{repo}/pulls/{number}/files"),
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


def _parse_time(value, where, key):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: missing {key}")
    try:
        return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{where}: unparseable {key} {value!r}") from exc


def review_time(item, where="review"):
    """A review's ``submitted_at``; there is no fallback to ``created_at``."""
    return _parse_time(item.get("submitted_at"), where, "submitted_at")


def comment_time(item, where="comment"):
    """A comment's ``created_at``."""
    return _parse_time(item.get("created_at"), where, "created_at")


def commit_time(commit):
    """The head commit's committer date; a review predating it is not at head."""
    if not isinstance(commit, dict):
        raise ValueError("head commit payload is not an object")
    _sha(commit, "sha", "head commit")
    block = commit.get("commit")
    if not isinstance(block, dict):
        raise ValueError("head commit: missing commit")
    committer = block.get("committer")
    if not isinstance(committer, dict):
        raise ValueError("head commit: missing commit.committer")
    return _parse_time(committer.get("date"), "head commit", "commit.committer.date")


def _login(item, where):
    user = item.get("user")
    if not isinstance(user, dict):
        raise ValueError(f"{where}: missing user")
    if not isinstance(user.get("login"), str) or not user["login"].strip():
        raise ValueError(f"{where}: missing user.login")
    return user["login"]


def validate(pr, commit, reviews, comments, files):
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
    commit_time(commit)
    if commit.get("sha") != head["sha"]:
        raise ValueError("head commit: sha does not match the pull request head")
    if not isinstance(reviews, list):
        raise ValueError("reviews payload is not a list")
    for index, item in enumerate(reviews):
        where = f"review[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        _text(item, "state", where)
        _sha(item, "commit_id", where)
        review_time(item, where)
        _login(item, where)
    if not isinstance(comments, list):
        raise ValueError("comments payload is not a list")
    for index, item in enumerate(comments):
        where = f"comment[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        _text(item, "body", where)
        comment_time(item, where)
        _login(item, where)
    if not isinstance(files, list):
        raise ValueError("pull request files payload is not a list")
    for index, item in enumerate(files):
        where = f"file[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where}: not an object")
        _text(item, "filename", where)
        previous = item.get("previous_filename")
        if previous is not None and (not isinstance(previous, str) or not previous.strip()):
            raise ValueError(f"{where}: previous_filename is not a non-empty string")
    changed_files = pr.get("changed_files")
    if isinstance(changed_files, bool) or not isinstance(changed_files, int):
        raise ValueError("pull request: changed_files is not an integer")
    if len(files) >= MAX_FILES:
        raise ValueError(
            f"pull request files payload has {len(files)} entries, at or past the "
            f"{MAX_FILES}-file API cap, so the touched set is incomplete"
        )
    if len(files) != changed_files:
        # #535: a payload shorter than the PR's own count is a prefix.
        raise ValueError(
            f"pull request files payload has {len(files)} entries but changed_files "
            f"is {changed_files}; the touched set is incomplete"
        )


def labels_of(pr):
    return {label["name"] for label in pr.get("labels") or []}


def changed_paths(files):
    """Every touched filename, both sides of a rename (#535).

    ``git mv`` out of the trust root plus a rewrite must not read as an
    unrelated file, so ``previous_filename`` is part of the set.
    """
    paths = set()
    for item in files:
        paths.add(item["filename"])
        if item.get("previous_filename"):
            paths.add(item["previous_filename"])
    return paths


def trust_root_touched(files):
    """True when the pull request writes the gate's own trust root (#532, #561)."""
    return any(path in TRUST_ROOT or path.startswith(TRUST_ROOT_DIRS)
               for path in changed_paths(files))


def owner_side_rows(files):
    """#568: refuse a head that rewrites the judge, or the policy it reads.

    ``R2`` asks these paths for a ``Security:`` clearance, but the clearance is
    a comment posted through the API: any account with write access can post
    one, including the pull request's own author. On the two paths that decide
    what every later head is judged by, that is the rewrite certifying itself,
    so no clearance is accepted here and the reason says so by name. The change
    belongs to the Owner-side route instead - a direct commit on ``main``, or
    the ruleset pin that makes the workflow come from ``refs/heads/main``.

    Renames count on both sides (#535), so a move through either path cannot
    hide a rewrite behind an unrelated filename.
    """
    paths = changed_paths(files)
    rows = []
    for path, rule, what in OWNER_SIDE:
        if path in paths:
            rows.append((
                False,
                rule,
                f"{path}: {what} is an Owner-side act - the base copy is what runs, "
                f"and a Security: clearance is postable by this head's own author, "
                f"so no pull request can certify this change (#568)",
            ))
    return rows


def tier_of(labels):
    """The single documented risk tier, or ``None`` when it is undecidable."""
    risk = sorted(name for name in labels if name.startswith("risk:"))
    if len(risk) != 1 or risk[0] not in RISK_TIERS:
        return None, risk
    return risk[0], risk


def seats_required(tier, policy):
    """The tier's seat count: the base-ref policy, else the documented default."""
    if tier == "risk:T3" and policy and "t3Seats" in policy:
        return policy["t3Seats"]
    return RISK_TIERS[tier]


def binds_head(review, sha, head_time):
    """A review counts at the head only when its own bytes agree with it.

    ``commit_id`` is mutable: #419's review ``6206078185`` was submitted for
    ``57437af`` and now reports ``c7a4afee``. The body's ``Verdict: … at <sha>``
    line is not mutable, and a review cannot predate the commit it reviews.
    """
    if review.get("commit_id") != sha:
        return False
    claimed = VERDICT_AT.search(review.get("body") or "")
    if claimed and claimed.group(1) != sha:
        return False
    return review_time(review) >= head_time


# A review that states a verdict. COMMENTED is not one: a later comment review
# does not retire an approval, while the latest opinionated row is the seat's
# effective state.
OPINIONATED = ("APPROVED", "CHANGES_REQUESTED", "DISMISSED")


def effective_reviews(reviews, multi_seat=False):
    """Each reviewer's latest opinionated review, one row per identity (#850).

    GitHub keeps every review row, including an APPROVED row whose reviewer's
    later verdict was DISMISSED, so filtering states alone read #780's 00:32
    state as an approval while GitHub had none: the two verdicts shared a
    submitted_at and the newer one (higher id) was DISMISSED. R1 counts seats,
    and one review account can hold both T3 seats, so on a multi-seat tier the
    declared seat is part of the identity, matching ``seat_identities``.
    """
    latest = {}
    for order, review in enumerate(reviews):
        if review.get("state") not in OPINIONATED:
            continue
        login = (review.get("user") or {}).get("login")
        declared = declared_seat(review) if multi_seat else None
        key = f"{login}|{declared}" if declared else login
        when = (review_time(review), review.get("id") or 0, order)
        if key not in latest or when > latest[key][0]:
            latest[key] = (when, review)
    return [review for _, review in latest.values()]


def approved_at(reviews, sha, head_time, policy=None, multi_seat=False):
    return [
        r for r in effective_reviews(reviews, multi_seat)
        if r.get("state") == "APPROVED"
        and authorised(r, policy)
        and binds_head(r, sha, head_time)
    ]


def changes_at(reviews, sha, head_time, policy=None, multi_seat=False):
    """Only an authorised reviewer's effective verdict can pin a PR red."""
    return [
        r for r in effective_reviews(reviews, multi_seat)
        if r.get("state") == "CHANGES_REQUESTED"
        and authorised(r, policy)
        and binds_head(r, sha, head_time)
    ]


def declared_seat(review):
    """The seat a review declares, or ``None`` when it declares none."""
    body = review.get("body") or ""
    match = SEAT.search(body)
    if match:
        return f"seat {int(match.group(1))} of {int(match.group(2))}"
    match = REVIEWER.search(body)
    if match:
        return "reviewer " + " ".join(match.group(1).split()).lower()
    return None


def seat_identities(reviews, need):
    """Distinct seats: one per account, or per declared seat when a tier needs two.

    This repo's review accounts share a login (HugoXK-bot), so a T3 PR's two
    seats are declared in the verdict body (`Seat: 1 of 2`, `Seat: 2 of 2`)
    rather than by two different logins. Declarations only split seats inside
    one account; two different accounts always count as two.
    """
    seats = set()
    for review in reviews:
        login = (review.get("user") or {}).get("login")
        declared = declared_seat(review) if need > 1 else None
        seats.add(f"{login}|{declared}" if declared else login)
    return seats


def owner_row(comments, sha, policy=None):
    for comment in comments:
        if not authorised(comment, policy) or not owner_authorised(comment):
            continue
        match = OWNER_ROW.match(comment.get("body") or "")
        if match and match.group(1) == sha:
            return comment
    return None


def security_state(comments, sha, policy=None):
    """The head's Security state: ``True`` clearance, ``False`` veto, ``None`` unset.

    Every authorised ``Security:`` comment that names the head sets the state:
    a clearance form sets it true, a veto (``BLOCKED``) or an unrecognised
    phrasing sets it false, ``Security: void`` clears it back to unset when it
    names the head or names no sha. A comment about another sha is ignored, and
    so is a void about another sha: a head-bound veto cannot be erased by a
    comment that does not name the head (#455). A full sha names the head
    exactly; a shorter 7+ hex prefix counts as naming it too when it carries a
    hex letter, so dates and plain numbers do not read as shas. This is the one
    body parser; R2 uses the tri-state so "no Security judgement" and "Security
    said no" cannot be read as the same answer (#455).
    """
    # One token scan for both paths. A 40-hex token names a commit exactly; a
    # 7-39 hex prefix names one only when it carries a hex letter, so dates and
    # plain numbers do not read as shas. 12-hex prefixes are this repo's review
    # convention, so clearance and veto rows written at one must still count.
    token = re.compile(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])")
    head = sha.lower()
    state = None
    for comment in sorted(comments, key=lambda item: comment_time(item)):
        if not authorised(comment, policy):
            continue
        body = (comment.get("body") or "").strip()
        if not body.startswith("Security:"):
            continue
        tokens = [tok for tok in token.findall(body.lower())
                  if len(tok) == 40 or re.search(r"[a-f]", tok)]
        named = any(head.startswith(tok) for tok in tokens)
        if "Security: void" in body:
            # A void is head-scoped like every other form: one that names
            # another sha must not erase a head-bound veto. A bare void names no
            # head, so it still clears the state.
            if named or not tokens:
                state = None
            continue
        if not named:
            continue
        state = bool(SECURITY_CLEAR.match(body))
    return state


def security_anchor(comments, sha, policy=None):
    """True only for an explicit, un-voided clearance from an authorised account."""
    return security_state(comments, sha, policy) is True


def evaluate(pr, commit, reviews, comments, files, policy=None):
    """Return ``[(ok, rule, reason), ...]`` for the five rules."""
    validate(pr, commit, reviews, comments, files)
    head = pr["head"]["sha"]
    head_time = commit_time(commit)
    labels = labels_of(pr)
    tier, risk = tier_of(labels)
    t3 = tier == "risk:T3"
    # #568: the Owner-side refusal is not a clearance question, so it is a row
    # of its own rather than a stronger R2 - a cleared trust-root PR still shows
    # its R2 line and is still refused.
    out = owner_side_rows(files)

    need = seats_required(tier, policy) if tier is not None else None

    if tier is None:
        detail = ", ".join(risk) if risk else "no risk:* label"
        out.append((False, "R1 seats", f"tier undecidable ({detail})"))
    else:
        approvals_at_head = approved_at(
            reviews, head, head_time, policy, multi_seat=need > 1)
        seats = seat_identities(approvals_at_head, need)
        out.append((len(seats) >= need, "R1 seats",
                    f"{len(seats)} distinct authorised APPROVED at head (need {need})"))

    sensitive = bool(labels & SENSITIVE)
    trust = trust_root_touched(files)
    security = security_state(comments, head, policy)
    if "security-block" in labels:
        # A stale label must not be read as clearance, and a clearance line
        # cannot outvote it: only removing the label clears this route (#455).
        out.append((False, "R2 security",
                    "security-block is set: fails until the label is removed"))
    elif security is False:
        # The window between posting Security's veto and someone applying the
        # label: the comment alone already blocks, at any tier and area (#455).
        out.append((False, "R2 security",
                    "Security: BLOCKED (or an unrecognised Security: form) at the head"))
    elif trust or (t3 and (sensitive or need == 1)):
        # #525: the policy note says a one-seat T3 carries a Security row
        # besides the review object; the area list is not a second gate on it.
        # #532: the gate's own trust root bypasses the area list entirely, so a
        # rewrite of the policy, the script or the workflow always needs it.
        required_by = ("the trust root (#532)" if trust
                       else "a sensitive area" if sensitive else "a one-seat T3")
        out.append((bool(security), "R2 security",
                    f"explicit Security: clearance at the head ({required_by})" if security
                    else "no explicit, un-voided Security: clearance at the head "
                         f"({required_by})"))
    else:
        out.append((True, "R2 security", "n/a (not T3 + sensitive area)"))

    if t3:
        row = owner_row(comments, head, policy)
        out.append((bool(row), "R3 owner",
                    "Owner row at the head from the repo owner" if row
                    else "no 'Owner approval — <head> — by|at ' comment from the Owner"))
    else:
        out.append((True, "R3 owner", "n/a (not risk:T3)"))

    multi_seat = need is not None and need > 1
    changes = changes_at(reviews, head, head_time, policy,
                         multi_seat=multi_seat)
    approvals = approved_at(reviews, head, head_time, policy,
                            multi_seat=multi_seat)
    if changes and approvals:
        newest = max(review_time(r) for r in approvals)
        fresh = [r for r in changes if review_time(r) > newest]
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


def fence(fetch, repo, number, post=None, target_url=None):
    """Refuse a head that redefines a workflow body, from a body it cannot edit.

    Runs from ``pull_request_target``, where the platform supplies the workflow
    from the **base** branch: the pull request cannot edit the fence that
    inspects it, which is the one thing the ``pull_request`` job cannot say about
    itself. A head that keeps the ``merge-gate`` job name and replaces the body
    with ``run: exit 0`` still produces that context green, so the fence writes a
    **failing** ``merge-gate`` status at the head: the rollup then carries a red
    row on that context, and a merge path that reads check runs refuses instead of
    certifying a gate that never executed.

    The compared set is every ``.github/workflows/*.yml`` body, base against head
    (#561): comparing one path let a head edit `merge-gate-fence.yml` - this very
    file - and still be certified, which is the hole this function exists to
    close.

    A head whose set is identical posts nothing at all and prints one ``FENCE
    OK`` line: on a pull request that does not touch a workflow the fence is
    invisible, which is the behaviour this card requires to stay exactly as it
    is. Everything else refuses, including a set it could not read: this is a
    merge gate, so "cannot verify" is a refusal, not silence (#561).
    """
    pr = fetch(f"/repos/{repo}/pulls/{number}")
    base_bodies, head_bodies, base, head = gate_workflow_bodies(fetch, repo, pr)
    base_digest = workflow_digest(base_bodies)
    head_digest = workflow_digest(head_bodies)
    changed = workflow_diff(base_bodies, head_bodies)
    if base_digest is not None and head_digest is not None and not changed:
        return True, [f"FENCE OK: every {GATE_WORKFLOW_DIR}/*.yml body at {short(head)} is "
                      f"identical to base {short(base)} (sha256 {head_digest}, "
                      f"{len(head_bodies)} files)"]
    if base_digest is None:
        detail = f"cannot read the workflow set at base {short(base)}"
        description = (f"the gate workflow set at base is unreadable - cannot certify the "
                       f"{FENCE_CONTEXT} context (#550)")
    elif head_digest is None:
        detail = f"the workflow set at {short(head)} is absent or unreadable"
        description = (f"gate workflow body at this head differs from base - the {FENCE_CONTEXT} "
                       f"context is not trustworthy (#550)")
    else:
        detail = (f"{len(changed)} workflow body/bodies at {short(head)} differ from base "
                  f"{short(base)} ({_first_changed(changed)}; base sha256 {base_digest}, "
                  f"head sha256 {head_digest})")
        description = (f"gate workflow body at this head differs from base - the {FENCE_CONTEXT} "
                       f"context is not trustworthy (#550)")
    lines = [f"FENCE REFUSE: {detail}",
             f"FENCE REFUSE: the `{FENCE_CONTEXT}` context at this head cannot be certified"]
    if isinstance(head, str) and SHA.fullmatch(head):
        if post is None:
            lines.append("FENCE STATUS: no writer configured - no status posted")
        else:
            try:
                post(f"/repos/{repo}/statuses/{head}", {
                    "state": "failure",
                    "context": FENCE_CONTEXT,
                    "description": description[:140],
                    "target_url": target_url,
                })
                lines.append(f"FENCE STATUS: failing {FENCE_CONTEXT} status posted at {short(head)}")
            except Exception as exc:  # noqa: BLE001 - the refusal is already printed
                lines.append(f"FENCE STATUS: post failed ({type(exc).__name__}: {exc})")
    return False, lines


def main(argv=None, fetcher=None, poster=None):
    parser = argparse.ArgumentParser(description="Evaluate the five merge-gate rules.")
    parser.add_argument("--repo", required=True, help="owner/name")
    parser.add_argument("--pr", required=True, type=int)
    parser.add_argument("--policy", help=f"review-policy.json path (default {POLICY_DEFAULT})")
    parser.add_argument(
        "--fence",
        action="store_true",
        help="refuse a head whose gate workflow body differs from its base (#550)",
    )
    args = parser.parse_args(argv)
    if args.fence:
        return _fence(args, fetcher, poster)
    try:
        fetch = fetcher
        if fetch is None:
            token = os.environ.get("GITHUB_TOKEN")
            if not token:
                raise ConfigError("GITHUB_TOKEN is not set")
            fetch = rest_fetcher(token)
        explicit = args.policy or os.environ.get("MERGE_GATE_POLICY")
        policy = load_policy(explicit or POLICY_DEFAULT, required=bool(explicit))
        pr, commit, reviews, comments, files = collect(fetch, args.repo, args.pr)
        results = evaluate(pr, commit, reviews, comments, files, policy)
        head = pr["head"]["sha"]
        trust = workflow_trust_row(fetch, args.repo, pr)
    except ConfigError as exc:
        print(f"FAIL R0 config: {exc}")
        print("MERGE-GATE FAIL at unknown (config)")
        return 1
    except ValueError as exc:
        print(f"FAIL R0 input: {exc}")
        print("MERGE-GATE FAIL at unknown (invalid payload)")
        return 1
    except Exception as exc:  # noqa: BLE001 - a gate must fail closed
        print(f"FAIL R0 api: {type(exc).__name__}: {exc}")
        print(f"MERGE-GATE FAIL at unknown ({type(exc).__name__})")
        return 1
    for ok, rule, reason in [trust] + results:
        print(f"{'PASS' if ok else 'FAIL'} {rule}: {reason}")
    passed = all(ok for ok, _, _ in [trust] + results)
    print(f"MERGE-GATE {'PASS' if passed else 'FAIL'} at {head}")
    return 0 if passed else 1


def _fence_failure_lines(fetch, write, repo, number, target_url, reason):
    """A fence run that could not finish reports as a refusal, not as silence.

    #561: the fence used to exit 0 with a ``FENCE ERROR`` line when its own read
    failed, so a broken fence and a satisfied fence produced the same rollup. On
    a P0 merge gate that is the wrong default: a run that cannot verify the
    workflow set posts the failing status it would have posted for a mismatch and
    exits non-zero. The cost is a red row on an honest head during a transient
    API failure, which one rerun clears; the alternative is certifying a head
    nobody checked.
    """
    lines = [f"FENCE REFUSE: the fence could not verify the workflow set ({reason})",
             f"FENCE REFUSE: the `{FENCE_CONTEXT}` context at this head cannot be certified"]
    head = None
    try:
        pr = fetch(f"/repos/{repo}/pulls/{number}") if fetch is not None else {}
        head = ((pr or {}).get("head") or {}).get("sha") if isinstance(pr, dict) else None
    except Exception:  # noqa: BLE001 - the refusal does not depend on reading it
        head = None
    if not isinstance(head, str) or not SHA.fullmatch(head):
        lines.append("FENCE STATUS: no resolvable head - no status posted, exit non-zero")
        return lines
    if write is None:
        lines.append("FENCE STATUS: no writer configured - no status posted, exit non-zero")
        return lines
    description = (f"the fence could not verify the gate workflow set ({reason}) - the "
                   f"{FENCE_CONTEXT} context is not trustworthy (#550)")
    try:
        write(f"/repos/{repo}/statuses/{head}", {
            "state": "failure",
            "context": FENCE_CONTEXT,
            "description": description[:140],
            "target_url": target_url,
        })
        lines.append(f"FENCE STATUS: failing {FENCE_CONTEXT} status posted at {short(head)}")
    except Exception as exc:  # noqa: BLE001 - the refusal is already printed
        lines.append(f"FENCE STATUS: post failed ({type(exc).__name__}: {exc})")
    return lines


def _fence(args, fetcher, poster):
    """The ``--fence`` mode: one ref-level comparison, no five-rule evaluation.

    Every failure path is closed (#561): a fence that cannot start, cannot read
    or crashes writes the failing ``merge-gate`` status and exits 1.
    ``ConfigError`` (no token) is included - a fence with no credential has no
    way to certify anything, so it must not read as a pass.
    """
    fetch = fetcher
    write = poster
    target = None
    lines = []
    ok = False
    try:
        token = os.environ.get("GITHUB_TOKEN")
        if fetch is None:
            if not token:
                raise ConfigError("GITHUB_TOKEN is not set")
            fetch = rest_fetcher(token)
        if write is None and token:
            write = rest_poster(token)
        run_id = os.environ.get("GITHUB_RUN_ID", "")
        target = (f"https://github.com/{args.repo}/actions/runs/{run_id}"
                  if run_id.isdigit() else None)
        ok, lines = fence(fetch, args.repo, args.pr, write, target)
    except Exception as exc:  # noqa: BLE001 - fail closed, never open
        reason = f"{type(exc).__name__}: {exc}"
        print(f"FENCE ERROR: {reason}")
        lines = _fence_failure_lines(fetch, write, args.repo, args.pr, target, reason)
        ok = False
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())