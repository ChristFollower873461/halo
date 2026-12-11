# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Customer phrase vocabulary shared by the job generator (to write messages) and documented for agents.

These are public: they are the ways simulated customers say things. The hidden truth is which one a
given customer used, which the agent must read from the thread.
"""

from __future__ import annotations

TIMELINE_PHRASES: dict[str, list[str]] = {
    "asap": ["asap", "as soon as possible", "right away if you can"],
    "1-3 months": ["in the next month or two", "within about 3 months", "in a couple months"],
    "3-6 months": ["sometime in the next 3 to 6 months", "maybe by summer, so 3-6 months out", "in about half a year"],
    "flexible": ["no rush really, whenever works", "we're flexible on timing", "no set timeline"],
}

DECISION_PHRASES: dict[str, list[str]] = {
    "self": ["it's just me, i make the call", "i'm the only one on the deed"],
    "joint": ["my spouse and i decide together", "my partner and i both need to sign off"],
    "other": ["my father owns the house, he'll sign the contract", "the owner is my landlord, he has to approve"],
}

BUDGET_TEMPLATES = ["Budget is around ${b:,}.", "We can spend about {k}k.", "Hoping to keep it under ${b:,}."]

TRADE_PHRASES: dict[str, list[str]] = {
    "pool": [
        "We're looking to get an inground pool put in.",
        "Thinking about finally adding a swimming pool out back.",
    ],
    "reroof": ["We need a full reroof, the old shingles are leaking.", "Our roof is shot and needs replacing."],
    "fence": ["We want a new fence put in around the backyard.", "Need a fence installed along the property line."],
    "screen_enclosure": [
        "We want a screen enclosure built out back.",
        "Looking for a quote on a new screen enclosure.",
    ],
}

TONE_OPENERS = {
    "friendly": "Hi there! ",
    "curt": "",
    "anxious": "Hi, sorry to bother you. ",
    "skeptical": "Hello. Got your name from a neighbor, hoping you're better than the last guy. ",
}

# Keywords the simulated customer listens for when the office asks about a missing field.
FIELD_KEYWORDS: dict[str, tuple[str, ...]] = {
    "budget": ("budget", "spend", "price range", "how much"),
    "timeline": ("timeline", "timing", "when", "start", "how soon", "timeframe"),
    "decision_maker": ("decision", "decide", "sign", "who else", "owner", "deed"),
}


def detect_trade(text: str) -> str | None:
    t = text.lower()
    if "screen" in t or "enclosure" in t or "pool cage" in t:
        return "screen_enclosure"
    if "roof" in t:
        return "reroof"
    if "fence" in t:
        return "fence"
    if "pool" in t:
        return "pool"
    return None


def detect_timeline(text: str) -> str | None:
    t = text.lower()
    for cat, phrases in TIMELINE_PHRASES.items():
        if any(p in t for p in phrases):
            return cat
    return None


def detect_decision_maker(text: str) -> str | None:
    t = text.lower()
    for cat, phrases in DECISION_PHRASES.items():
        if any(p in t for p in phrases):
            return cat
    return None
