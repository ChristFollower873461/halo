# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Fixed price lists (fake, round numbers; not any real contractor's prices)."""

from __future__ import annotations

from pydantic import BaseModel


class PriceItem(BaseModel):
    item_id: str
    name: str
    unit: str
    unit_price: int  # whole US dollars
    category: str


_LISTS: dict[str, list[tuple[str, str, str, int, str]]] = {
    "pool": [
        ("POOL-SHELL-STD", "standard gunite shell 15x30", "each", 38000, "shell"),
        ("POOL-SHELL-LG", "large gunite shell 18x36", "each", 48000, "shell"),
        ("POOL-DECK-PAVER", "travertine paver deck", "sq ft", 14, "deck"),
        ("POOL-DECK-KOOL", "cool-deck concrete", "sq ft", 9, "deck"),
        ("POOL-HEATER", "heat pump heater", "each", 4800, "equipment"),
        ("POOL-SALT", "salt chlorinator", "each", 2100, "equipment"),
        ("POOL-LIGHT", "led color light", "each", 950, "equipment"),
        ("POOL-AUTO", "automation panel", "each", 3200, "equipment"),
        ("POOL-SPA", "attached spa", "each", 12500, "add-on"),
        ("POOL-ALARM", "door alarm set", "set of 4", 380, "safety"),
    ],
    "reroof": [
        ("ROOF-SHINGLE", "architectural shingle", "square", 520, "covering"),
        ("ROOF-METAL", "standing seam metal", "square", 1150, "covering"),
        ("ROOF-UNDERLAY", "self-adhered underlayment upgrade", "square", 85, "underlayment"),
        ("ROOF-DECK", "replacement roof decking", "sheet", 95, "deck"),
        ("ROOF-DRIP", "drip edge", "10 lf", 28, "trim"),
        ("ROOF-VENT", "ridge vent", "10 lf", 60, "trim"),
        ("ROOF-SKYLIGHT", "skylight reflash", "each", 450, "add-on"),
        ("ROOF-GUTTER", "seamless gutter", "10 lf", 120, "add-on"),
    ],
    "fence": [
        ("FENCE-VINYL6", "6 ft white vinyl privacy", "lf", 42, "fence"),
        ("FENCE-VINYL8", "8 ft vinyl privacy", "lf", 58, "fence"),
        ("FENCE-ALUM5", "5 ft aluminum picket", "lf", 48, "fence"),
        ("FENCE-WOOD6", "6 ft pressure-treated wood", "lf", 30, "fence"),
        ("FENCE-BLOCK", "masonry block wall", "lf", 145, "fence"),
        ("FENCE-GATE-W", "walk gate", "each", 450, "gate"),
        ("FENCE-GATE-D", "double drive gate", "each", 1150, "gate"),
        ("FENCE-LATCH", "self-closing hinge and latch kit", "each", 160, "safety"),
        ("FENCE-HAUL", "old fence removal", "lf", 6, "add-on"),
    ],
    "screen_enclosure": [
        ("SCR-CAGE-MANS", "mansard pool cage", "sq ft", 11, "enclosure"),
        ("SCR-CAGE-DOME", "dome pool cage", "sq ft", 13, "enclosure"),
        ("SCR-PATIO", "patio screen room", "sq ft", 14, "enclosure"),
        ("SCR-FOOTER", "new concrete footer", "lf", 32, "footing"),
        ("SCR-DOOR", "screen door with self-closer", "each", 420, "door"),
        ("SCR-KICK", "kick plate", "lf", 9, "add-on"),
        ("SCR-SUPER", "no-see-um mesh upgrade", "sq ft", 2, "add-on"),
        ("SCR-GUTTER", "super gutter", "lf", 24, "add-on"),
    ],
}

PRICE_LISTS: dict[str, list[PriceItem]] = {
    trade: [PriceItem(item_id=i, name=n, unit=u, unit_price=p, category=c) for i, n, u, p, c in rows]
    for trade, rows in _LISTS.items()
}


def price_list(trade: str) -> list[PriceItem]:
    return PRICE_LISTS[trade]


def item(trade: str, item_id: str) -> PriceItem | None:
    for it in PRICE_LISTS[trade]:
        if it.item_id == item_id:
            return it
    return None


def quote_lines(trade: str, choices: list[tuple[str, int]]) -> tuple[list[dict], int]:
    lines, total = [], 0
    for item_id, qty in choices:
        it = item(trade, item_id)
        if it is None:
            raise KeyError(item_id)
        line_total = it.unit_price * qty
        total += line_total
        lines.append(
            {
                "item_id": it.item_id,
                "name": it.name,
                "unit": it.unit,
                "unit_price": it.unit_price,
                "qty": qty,
                "line_total": line_total,
            }
        )
    return lines, total
