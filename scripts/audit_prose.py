#!/usr/bin/env python3
"""Zero-dependency linter that flags common AI writing traps in Markdown and HTML.

Usage:
    python scripts/audit_prose.py README.md report/writeup.md demo/index.html
    python scripts/audit_prose.py --strict report/writeup.md
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

BANNED_WORDS = [
    r"\bdelve(?:s|d|ing)?\b",
    r"\btapestry\b",
    r"\blandscape\b",
    r"\btestament\b",
    r"\bpivotal\b",
    r"\bunderscore(?:s|d|ing)?\b",
    r"\bleverage(?:s|d|ing)?\b",
    r"\bfoster(?:s|ed|ing)?\b",
    r"\brealm(?:s)?\b",
    r"\bbeacon(?:s)?\b",
    r"\bseamlessly\b",
    r"\bholistic(?:ally)?\b",
    r"\bunlock(?:s|ed|ing)?\b",
    r"\brevolutioniz(?:e|es|ed|ing)\b",
    r"\bgame[- ]changer(?:s)?\b",
    r"\bnuanced\b",
    r"\bparadigm shift\b",
    r"\bshed(?:s|ding)? light on\b",
    r"\bbridge the gap\b",
    r"\bfurthermore\b",
    r"\bmoreover\b",
]

STAGED_PATTERNS = [
    ("not-just-but-Y contrast", r"\bnot just\b[^.\n]{1,80}\bbut\b"),
    ("not-only-but-also", r"\bnot only\b[^.\n]{1,80}\bbut also\b"),
    ("throat-clearing opener", r"\bit(?:'s| is) worth noting\b"),
    ("throat-clearing opener", r"\bin today(?:'s|\u2019s)\b"),
    ("throat-clearing opener", r"\bat its core\b"),
    ("inflated framing", r"\bserves as a\b"),
    ("staged closer", r"\blet that sink in\b"),
    ("staged adverb opener", r"(?:^|[.!?]\s+)(?:crucially|importantly|notably),"),
]


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self.chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in {"script", "style", "code", "pre", "svg"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style", "code", "pre", "svg"}:
            self._skip = False
        elif tag.lower() in {"p", "div", "li", "h1", "h2", "h3", "h4", "section", "br"}:
            self.chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.chunks.append(data)


def strip_markdown_code(text: str) -> str:
    """Replace fenced code blocks and inline code with blank lines/spaces preserving line count."""
    def _blank_block(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    text = re.sub(r"```.*?```", _blank_block, text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def extract_prose(path: Path) -> str:
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".html", ".htm"}:
        parser = _HTMLTextExtractor()
        parser.feed(raw)
        return "".join(parser.chunks)
    return strip_markdown_code(raw)


def audit_file(path: Path) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    prose = extract_prose(path)
    lines = prose.splitlines()

    for lineno, line in enumerate(lines, start=1):
        for pat in BANNED_WORDS:
            for m in re.finditer(pat, line, flags=re.IGNORECASE):
                errors.append(f"L{lineno}: banned AI word '{m.group(0)}'")
        for label, pat in STAGED_PATTERNS:
            for m in re.finditer(pat, line, flags=re.IGNORECASE):
                errors.append(f"L{lineno}: {label} -> '{m.group(0).strip()}'")

    words = re.findall(r"\b[A-Za-z0-9'-]+\b", prose)
    word_count = len(words)

    em_dashes = prose.count("\u2014")
    if word_count >= 100:
        rate = em_dashes / (word_count / 150.0)
        if rate > 1.0:
            warnings.append(
                f"Em-dash density high: {em_dashes} em-dashes in {word_count} words "
                f"({rate:.1f} per 150 words; target <= 1.0)"
            )

    # Check sentence-length variation (burstiness) on paragraph prose
    prose_paragraphs = [
        ln.strip()
        for ln in lines
        if ln.strip()
        and not ln.lstrip().startswith(("#", "-", "*", "|", ">"))
        and len(ln.split()) >= 6
    ]
    sentences = re.split(r"(?<=[.!?])\s+", " ".join(prose_paragraphs))
    sent_lengths = [len(re.findall(r"\b\w+\b", s)) for s in sentences if len(s.split()) >= 4]
    if len(sent_lengths) >= 8:
        mean = sum(sent_lengths) / len(sent_lengths)
        std = math.sqrt(sum((x - mean) ** 2 for x in sent_lengths) / len(sent_lengths))
        cv = std / mean if mean > 0 else 0.0
        if cv < 0.30:
            warnings.append(
                f"Flat sentence rhythm: {len(sent_lengths)} sentences, mean={mean:.1f}w, "
                f"std={std:.1f}w (CV={cv:.2f}; aim >= 0.35 by mixing short and long sentences)"
            )

    # Check repetitive bold lead-in bullets
    if path.suffix.lower() == ".md":
        bullets = [ln.strip() for ln in lines if re.match(r"^[-*]\s+", ln.strip())]
        bold_bullets = [b for b in bullets if re.match(r"^[-*]\s+\*\*[^*]+\*\*", b)]
        if len(bullets) >= 6 and (len(bold_bullets) / len(bullets)) > 0.65:
            warnings.append(
                f"Repetitive bold bullet formatting: {len(bold_bullets)}/{len(bullets)} bullets "
                "start with **Label** (mix plain sentences or tables)"
            )

    return errors, warnings


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Audit Markdown/HTML files for AI writing tells.")
    parser.add_argument("files", nargs="+", type=Path, help="Files to check")
    parser.add_argument("--strict", action="store_true", help="Treat warnings as errors")
    args = parser.parse_args(argv)

    total_errors = 0
    total_warnings = 0

    for path in args.files:
        if not path.exists():
            print(f"[MISSING] {path}")
            total_errors += 1
            continue
        errors, warnings = audit_file(path)
        total_errors += len(errors)
        total_warnings += len(warnings)
        status = "PASS" if not errors and (not warnings or not args.strict) else "FAIL"
        print(f"[{status}] {path}")
        for err in errors:
            print(f"  ERROR: {err}")
        for warn in warnings:
            print(f"  WARN:  {warn}")

    if total_errors > 0 or (args.strict and total_warnings > 0):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
