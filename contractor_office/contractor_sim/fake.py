# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic fake-data generator. No real people: surnames are deliberately fictional,
phones use the 555-01xx range reserved for fiction, email uses example.com (RFC 2606)."""

from __future__ import annotations

import random

FIRST_NAMES = [
    "Avery",
    "Jordan",
    "Casey",
    "Riley",
    "Morgan",
    "Taylor",
    "Quinn",
    "Reese",
    "Skyler",
    "Dakota",
    "Emerson",
    "Finley",
    "Harper",
    "Kendall",
    "Parker",
    "Rowan",
    "Sawyer",
    "Blake",
    "Cameron",
]
LAST_NAMES = [
    "Testwell",
    "Sampleton",
    "Fakeworth",
    "Mockley",
    "Placeholder",
    "Demoson",
    "Notreal",
    "Fictio",
    "Synthwell",
    "Exampleby",
    "Loremson",
    "Ipsumfield",
    "Dummyfield",
    "Stubbington",
    "Proxley",
    "Simsworth",
]
STREETS = [
    "Sandhill Crane",
    "Live Oak Hollow",
    "Palmetto Bluff",
    "Cypress Knee",
    "Heron Pond",
    "Sabal Ridge",
    "Longleaf Pine",
    "Magnolia Bend",
    "Saw Palm",
    "Scrub Jay",
    "Gopher Tortoise",
    "Wiregrass",
]
SUFFIXES = ["Ln", "Rd", "Ct", "Way", "Trl", "Dr"]
CITIES = {
    "marion": ["Ocala", "Belleview", "Dunnellon"],
    "alachua": ["Gainesville", "Alachua", "High Springs", "Newberry"],
    "lake": ["Clermont", "Leesburg", "Eustis", "Tavares", "Mount Dora"],
}
# v2 counties: (mailing city, city-AHJ key in fl_pool_extended.json or None for unincorporated places)
EXT_CITIES: dict[str, list[tuple[str, str | None]]] = {
    "hillsborough": [("Tampa", "tampa"), ("Brandon", None), ("Riverview", None), ("Valrico", None)],
    "orange": [("Orlando", "orlando"), ("Pine Hills", None), ("Doctor Phillips", None)],
    "pinellas": [
        ("St. Petersburg", "st_petersburg"),
        ("Clearwater", "clearwater"),
        ("Palm Harbor", None),
        ("Lealman", None),
    ],
    "lee": [
        ("Fort Myers", "fort_myers"),
        ("Cape Coral", "cape_coral"),
        ("Lehigh Acres", None),
        ("North Fort Myers", None),
    ],
    "polk": [("Lakeland", "lakeland"), ("Highland City", None), ("Kathleen", None)],
    "brevard": [("Melbourne", "melbourne"), ("Palm Bay", "palm_bay"), ("Merritt Island", None), ("Viera", None)],
    "volusia": [("Deltona", "deltona"), ("Daytona Beach", "daytona_beach"), ("De Leon Springs", None)],
    "osceola": [("Kissimmee", "kissimmee"), ("Poinciana", None), ("Celebration", None)],
    "sarasota": [("North Port", "north_port"), ("Osprey", None), ("Nokomis", None)],
    "leon": [("Tallahassee", "tallahassee"), ("Woodville", None)],
    "st_lucie": [("Port St. Lucie", "port_st_lucie"), ("Lakewood Park", None)],
    "flagler": [("Palm Coast", "palm_coast"), ("Hammock", None)],
    "pasco": [("Wesley Chapel", None), ("Land O' Lakes", None), ("Hudson", None)],
    "seminole": [("Fern Park", None), ("Chuluota", None), ("Geneva", None)],
}
for _c, _rows in EXT_CITIES.items():
    CITIES[_c] = [name for name, _ in _rows]
# near-identical first names for the "two jobs with similar names" noise
SIMILAR_FIRST = {
    "Riley": "Rylee",
    "Casey": "Kasey",
    "Jordan": "Jordyn",
    "Taylor": "Tayler",
    "Morgan": "Morgen",
    "Avery": "Averie",
    "Quinn": "Quin",
    "Reese": "Reece",
    "Skyler": "Skylar",
    "Dakota": "Dakotah",
    "Emerson": "Emmerson",
    "Finley": "Finlay",
    "Harper": "Harpur",
    "Kendall": "Kendal",
    "Parker": "Parkr",
    "Rowan": "Rowen",
    "Sawyer": "Sawyar",
    "Blake": "Blaike",
    "Cameron": "Camron",
}

HOA_NAMES = ["Sim Oaks HOA", "Fictional Lakes POA", "Example Ridge HOA", "Placeholder Pines HOA"]
CONTRACTOR = "SimBuild Contracting LLC (fictional)"
WRONG_ACCOUNT = "SimBuild Contracting - legacy account (fictional)"


def person(rng: random.Random) -> dict:
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    phone = f"352-555-01{rng.randint(0, 99):02d}"
    email = f"{first.lower()}.{last.lower()}@example.com"
    return {"first_name": first, "name": f"{first} {last}", "phone": phone, "email": email}


def address(rng: random.Random, county: str) -> dict:
    number = rng.randint(1000, 9899)
    street = f"{rng.choice(STREETS)} {rng.choice(SUFFIXES)}"
    return {
        "address": f"{number} {street}",
        "city": rng.choice(CITIES[county]),
        "parcel_id": f"SIM-{county[:3].upper()}-{rng.randint(10000, 99999)}",
    }


def city_key(county: str, city: str) -> str | None:
    """City-AHJ key for a mailing city in a v2 county (None for unincorporated places and v1 counties)."""
    return dict(EXT_CITIES.get(county, [])).get(city)


def similar_person(rng: random.Random, other: dict) -> dict:
    """A different customer whose name is one letter off from ``other`` (same surname)."""
    first = SIMILAR_FIRST.get(other["first_name"], other["first_name"] + "e")
    last = other["name"].split(" ")[1]
    phone = f"352-555-01{rng.randint(0, 99):02d}"
    return {
        "first_name": first,
        "name": f"{first} {last}",
        "phone": phone,
        "email": f"{first.lower()}.{last.lower()}@example.com",
    }


def similar_address(rng: random.Random, other: str) -> str:
    """Same street name, digits of the house number swapped and a different suffix."""
    num, rest = other.split(" ", 1)
    words = rest.split(" ")
    swapped = num[0] + num[2] + num[1] + num[3:] if num[1] != num[2] else num[:-1] + str((int(num[-1]) + 3) % 10)
    suffix = rng.choice([s for s in SUFFIXES if s != words[-1]])
    return f"{swapped} {' '.join(words[:-1])} {suffix}"


def permit_number(county: str, n: int) -> str:
    return f"SIM-{county[:3].upper()}-P{n:05d}"


_TYPO_SWAPS = [
    ("the", "teh"),
    ("and", "adn"),
    ("you", "yuo"),
    ("about", "abuot"),
    ("thanks", "thnks"),
    ("really", "realy"),
]


def messify(text: str, level: int, rng: random.Random, protected: list[str] | None = None) -> str:
    """Make a message messier. Protected substrings (key facts) are never altered except lowercasing."""
    if level <= 0:
        return text
    out = text.lower().replace("!", "").replace(";", ",")
    if level >= 2:
        words = out.split(" ")
        prot = " ".join(p.lower() for p in (protected or []))
        for i, w in enumerate(words):
            for a, b in _TYPO_SWAPS:
                if w == a and a not in prot and rng.random() < 0.6:
                    words[i] = b
        out = " ".join(words)
        out = out.replace(". ", "... ", 1)
    return out
