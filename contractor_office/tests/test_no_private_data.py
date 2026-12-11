# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Privacy gate: nothing private in data/ or anywhere in the source tree.

Scans every text file in the repo (data/, code, docs, results; not .git/.venv/caches) for:
- US phone numbers other than the fictional 555-01xx block;
- any email domain other than example.com / example.invalid;
- absolute home-directory paths (/Users/<name>/, /home/<name>/);
- names from a private blocklist, when CONTRACTOR_SIM_BLOCKLIST points at it (the list is kept outside the repo so the
  public tree never contains the names it guards against; the test is skipped without it).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from contractor_sim.privacy import bad_emails, bad_phones, blocked_re, home_paths, load_blocklist

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "runs"}


def text_files() -> list[Path]:
    out = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in SKIP_DIRS for part in p.relative_to(ROOT).parts):
            continue
        try:
            p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        out.append(p)
    return out


FILES = text_files()


def _rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def test_scan_covers_data_and_source():
    rels = {_rel(p) for p in FILES}
    assert "data/rules/fl_pool_extended.json" in rels and "data/jobs/heldout.jsonl" in rels
    assert "contractor_sim/engine.py" in rels and "README.md" in rels and "tests/test_no_private_data.py" in rels
    assert len(FILES) > 40


def test_no_blocked_names():
    pat = blocked_re(load_blocklist())
    if pat is None:
        pytest.skip("CONTRACTOR_SIM_BLOCKLIST not set (private name list lives outside the repo)")
    hits = [(_rel(p), "<blocked term>") for p in FILES if pat.search(p.read_text())]
    assert not hits, hits


def test_only_fictional_phone_numbers():
    hits = [(_rel(p), bad_phones(p.read_text())[:3]) for p in FILES if bad_phones(p.read_text())]
    assert not hits, hits


def test_only_reserved_email_domains():
    hits = [(_rel(p), bad_emails(p.read_text())[:3]) for p in FILES if bad_emails(p.read_text())]
    assert not hits, hits


def test_no_home_directory_paths():
    hits = [(_rel(p), home_paths(p.read_text())[:1]) for p in FILES if home_paths(p.read_text())]
    assert not hits, hits


@pytest.mark.parametrize(
    "sample, phones, emails, homes",
    [
        ("call 352-555-0142 or a.b@example.com", 0, 0, 0),
        ("call (407) 8" + "36-1234", 1, 0, 0),
        ("x@" + "gmail.com", 0, 1, 0),
        ("see /Us" + "ers/someone/project", 0, 0, 1),
    ],
)
def test_detectors_work(sample, phones, emails, homes):
    assert len(bad_phones(sample)) == phones
    assert len(bad_emails(sample)) == emails
    assert len(home_paths(sample)) == homes


def test_blocklist_matching(tmp_path):
    f = tmp_path / "blocklist.txt"
    f.write_text("# private names\nacme\nzed corp\n")
    pat = blocked_re(load_blocklist(str(f)))
    assert pat.search("Ask ACME today") and pat.search("x@acmepools.example.com") and pat.search("zed corp")
    assert not pat.search("our slogans") and blocked_re([]) is None
