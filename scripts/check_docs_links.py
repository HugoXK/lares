"""Fail when a documentation link points at a missing file or heading.

Scans ``docs/**/*.md`` and ``README.md`` for Markdown links/images and HTML
``href``/``src`` attributes. Relative paths must resolve on disk and a
``#fragment`` must match a heading in the target page, slugged exactly as the
site does (``scripts/gen_docs_reference.py`` owns that slug function). Exit
status is ``1`` when anything dangles; CI gates on it.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys
from typing import Dict, Iterable, List, Set

from gen_docs_reference import ROOT, slug

SKIP_SCHEMES = ("http://", "https://", "mailto:", "tel:", "data:", "//")
MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+[\"'][^\"']*[\"'])?\)")
HTML_LINK = re.compile(r"(?:href|src)=[\"']([^\"']+)[\"']")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def _anchors(path: pathlib.Path) -> Set[str]:
    found: Set[str] = set()
    for line in path.read_text().splitlines():
        match = HEADING.match(line)
        if match:
            found.add(slug(match.group(2)))
    return found


def _links(path: pathlib.Path) -> Iterable[str]:
    text = path.read_text()
    for pattern in (MARKDOWN_LINK, HTML_LINK):
        for match in pattern.finditer(text):
            yield match.group(1).strip()


def _resolve(root: pathlib.Path, base: pathlib.Path, target: str) -> pathlib.Path:
    candidate = pathlib.Path(target)
    if candidate.is_absolute():
        candidate = root / candidate.relative_to("/")
    else:
        candidate = base / candidate
    if candidate.exists():
        return candidate
    if candidate.suffix == "" and candidate.with_suffix(".md").exists():
        return candidate.with_suffix(".md")
    return candidate


def check(root: pathlib.Path = ROOT) -> List[str]:
    pages = sorted((root / "docs").rglob("*.md")) + [root / "README.md"]
    anchors: Dict[pathlib.Path, Set[str]] = {}
    errors: List[str] = []
    for page in pages:
        if not page.exists():
            continue
        for target in _links(page):
            if target.startswith(SKIP_SCHEMES):
                continue
            location, _, fragment = target.partition("#")
            resolved = page if not location else _resolve(root, page.parent, location)
            if not resolved.exists():
                errors.append(f"{page.relative_to(root)}: missing {target}")
                continue
            if fragment and resolved.suffix == ".md":
                if resolved not in anchors:
                    anchors[resolved] = _anchors(resolved)
                if fragment not in anchors[resolved]:
                    errors.append(f"{page.relative_to(root)}: missing anchor {target}")
    return errors


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, default=ROOT)
    args = parser.parse_args(argv)
    errors = check(args.root.resolve())
    for error in errors:
        print(error)
    if errors:
        print(f"{len(errors)} broken documentation link(s)")
        return 1
    print("documentation links ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
