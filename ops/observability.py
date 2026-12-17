"""Checked-in observability assets for the P61a SLIs (#627)."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
RULES = Path("ops/prometheus/lares.rules.yml")
SLO_RULES = Path("ops/prometheus/slo.rules.yml")
RULE_FILES = (RULES, SLO_RULES)
DASHBOARD = Path("ops/grafana/lares-overview.json")
RUNBOOK = Path("docs/OPERATIONS.md")

_METRIC = re.compile(r"\blares_[a-z0-9_]+\b")
_SUFFIXES = ("_bucket", "_sum", "_count")
_SEVERITIES = {"warning", "critical"}


def source_metrics(root: Path = ROOT) -> Set[str]:
    """Metric names the code actually emits, from literals and constants.

    Dynamic names built with f-strings are deliberately not guessed; an asset
    that needs one of those must be paired with a literal or a constant, which
    is the small push that keeps a dashboard tied to the code.
    """

    names: Set[str] = set()
    for path in sorted((root / "lares").glob("*.py")):
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Dynamic names built with f-strings are not guessed, but a
                # literal passed to a metric method *or* to a decorator that
                # later records it (``_observe_latency``) counts.
                for argument in node.args:
                    _add_literal(names, argument)
            elif isinstance(node, ast.Assign):
                _add_literal(names, node.value)
    return names


def _add_literal(names: Set[str], node: ast.AST) -> None:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("lares_")
    ):
        names.add(node.value)


def known_metric(reference: str, names: Iterable[str]) -> bool:
    """A Prometheus histogram exposes ``_bucket``/``_sum``/``_count`` too."""

    if reference in names:
        return True
    for suffix in _SUFFIXES:
        if reference.endswith(suffix) and reference[: -len(suffix)] in names:
            return True
    return False


def parse_alerts(text: str) -> List[Dict[str, object]]:
    """Read the flat alert fields this repository writes.

    The rules file is checked in by us, so a small field reader is enough: every
    alert starts with ``- alert:`` and each field is one indented ``key: value``
    line. A field written as a block scalar (``expr: |``) keeps its continuation
    lines, because the metric names the gate looks for live there; reading only
    the ``|`` would make the check pass on a rule that names nothing. Keeping
    the parser strict is the point -- an unreadable rule is a failure, not
    something to skip.
    """

    alerts: List[Dict[str, object]] = []
    current: Optional[Dict[str, object]] = None
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        raw = lines[index]
        line = raw.strip()
        index += 1
        if line.startswith("- alert:"):
            current = {"alert": line.split(":", 1)[1].strip()}
            current["labels"] = {}
            current["annotations"] = {}
            alerts.append(current)
            continue
        if current is None or ":" not in line:
            continue
        key, value = line.split(":", 1)
        value = value.strip().strip('"')
        if value[:1] in ("|", ">") and not value.strip("|>+-"):
            indent = len(raw) - len(raw.lstrip())
            block: List[str] = []
            while index < len(lines):
                following = lines[index]
                if following.strip() and len(following) - len(following.lstrip()) <= indent:
                    break
                block.append(following.strip())
                index += 1
            value = "\n".join(part for part in block if part)
        if key == "severity":
            current["labels"]["severity"] = value  # type: ignore[index]
        elif key == "summary":
            current["annotations"]["summary"] = value  # type: ignore[index]
        elif key == "runbook_url":
            current["annotations"]["runbook_url"] = value  # type: ignore[index]
        elif key in ("expr", "for"):
            current[key] = value
    return alerts


def _headings(text: str) -> Set[str]:
    return {
        line.strip().lstrip("#").strip()
        for line in text.splitlines()
        if line.lstrip().startswith("#")
    }


def check_dashboard(root: Path = ROOT, names: Optional[Set[str]] = None) -> List[str]:
    """Every panel needs a query, and every query a metric the code emits."""

    problems: List[str] = []
    names = source_metrics(root) if names is None else names
    try:
        dashboard = json.loads((root / DASHBOARD).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"{DASHBOARD}: {error}"]
    panels = dashboard.get("panels") if isinstance(dashboard, dict) else None
    if not isinstance(panels, list) or not panels:
        return [f"{DASHBOARD}: no panels"]
    for index, panel in enumerate(panels):
        if not isinstance(panel, dict) or not panel.get("title"):
            problems.append(f"{DASHBOARD}: panel {index} has no title")
            continue
        targets = panel.get("targets")
        if not isinstance(targets, list) or not targets:
            problems.append(f"{DASHBOARD}: {panel['title']} has no target")
            continue
        for target in targets:
            expr = target.get("expr") if isinstance(target, dict) else None
            if not expr:
                problems.append(f"{DASHBOARD}: {panel['title']} has no expr")
                continue
            for reference in _METRIC.findall(expr):
                if not known_metric(reference, names):
                    problems.append(
                        f"{DASHBOARD}: {panel['title']} references {reference}"
                    )
    return problems


def _check_rules(
    root: Path, path: Path, names: Set[str], headings: Set[str]
) -> List[str]:
    """One rules file: every alert names an emitted metric and a runbook step."""

    problems: List[str] = []
    try:
        text = (root / path).read_text(encoding="utf-8")
    except OSError as error:
        return [f"{path}: {error}"]
    alerts = parse_alerts(text)
    if not alerts:
        problems.append(f"{path}: no alerts")
    seen: Set[str] = set()
    for alert in alerts:
        name = str(alert.get("alert") or "")
        if not name.startswith("Lares"):
            problems.append(f"{path}: alert {name!r} must start with Lares")
        if name in seen:
            problems.append(f"{path}: duplicate alert {name}")
        seen.add(name)
        if not alert.get("expr"):
            problems.append(f"{path}: {name} has no expr")
        else:
            for reference in _METRIC.findall(str(alert["expr"])):
                if not known_metric(reference, names):
                    problems.append(f"{path}: {name} references {reference}")
        if not alert.get("for"):
            problems.append(f"{path}: {name} has no for")
        severity = (alert.get("labels") or {}).get("severity")  # type: ignore[union-attr]
        if severity not in _SEVERITIES:
            problems.append(f"{path}: {name} has severity {severity!r}")
        annotations = alert.get("annotations") or {}  # type: ignore[assignment]
        if not annotations.get("summary"):
            problems.append(f"{path}: {name} has no summary")
        if not annotations.get("runbook_url"):
            problems.append(f"{path}: {name} has no runbook_url")
        if name not in headings:
            problems.append(f"{RUNBOOK}: no runbook section for {name}")
    return problems


def check_assets(root: Path = ROOT) -> List[str]:
    """Return every asset problem; an empty list means the gate passes."""

    problems: List[str] = []
    names = source_metrics(root)
    problems.extend(check_dashboard(root, names))
    try:
        headings = _headings((root / RUNBOOK).read_text(encoding="utf-8"))
    except OSError as error:
        problems.append(f"{RUNBOOK}: {error}")
        headings = set()
    for path in RULE_FILES:
        problems.extend(_check_rules(root, path, names, headings))
    return problems
