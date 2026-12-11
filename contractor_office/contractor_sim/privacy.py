# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Privacy gate helpers (used by tests/test_no_private_data.py).

Public checks (always on): US phone numbers outside the fictional 555-01xx block, email domains other than
example.com / example.invalid, and absolute home-directory paths.

Private name check (optional): set ``CONTRACTOR_SIM_BLOCKLIST`` to a newline-separated file of names that must never
appear (one term per line, ``#`` comments allowed). The list itself is kept outside the repository on purpose, so the
public tree never contains the names it guards against.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ALLOWED_EMAIL_DOMAINS = ("example.com", "example.invalid")
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@((?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})")
# US phone numbers: 352-555-0142, (352) 555-0142, 352.555.0142, +1 352 555 0142
PHONE_RE = re.compile(r"(?<![\d-])(?:\+?1[-. ])?\(?(\d{3})\)?[-. ](\d{3})[-. ](\d{4})(?![\d-])")
HOME_PATH_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+/")


def load_blocklist(path: str | None = None) -> list[str]:
    """Terms from the private blocklist file (``CONTRACTOR_SIM_BLOCKLIST``), or [] when it is not configured."""
    path = path or os.environ.get("CONTRACTOR_SIM_BLOCKLIST")
    if not path or not Path(path).is_file():
        return []
    terms = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            terms.append(line)
    return terms


def blocked_re(terms: list[str]) -> re.Pattern | None:
    """Case-insensitive pattern matching any term at a word start (so 'x@<term>pools.com' still matches)."""
    if not terms:
        return None
    return re.compile("|".join(r"\b" + re.escape(t) for t in terms), re.I)


def bad_phones(text: str) -> list[str]:
    out = []
    for m in PHONE_RE.finditer(text or ""):
        if m.group(2) == "555" and m.group(3).startswith("01"):
            continue  # 555-0100..0199: reserved for fiction
        out.append(m.group(0))
    return out


def bad_emails(text: str) -> list[str]:
    out = []
    for m in EMAIL_RE.finditer(text or ""):
        dom = m.group(1).lower()
        if not any(dom == d or dom.endswith("." + d) for d in ALLOWED_EMAIL_DOMAINS):
            out.append(m.group(0))
    return out


def home_paths(text: str) -> list[str]:
    return HOME_PATH_RE.findall(text or "")
