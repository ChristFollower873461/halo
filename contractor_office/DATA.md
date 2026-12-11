# Data provenance

Everything in this repo is either **fake** (made by a fixed-seed generator), **public** (county permit rules, cited
below) or **synthetic scenario text** written for the simulator. There is **no real customer or company data**: no
real names, addresses, phones, emails, parcel or permit numbers, logins, documents or prices.

## Fake (generated)

| Data | Where | How it is fake |
|---|---|---|
| Customers | `contractor_sim/fake.py` | First names come from a generic list. Surnames are obviously fictional (`Testwell`, `Sampleton`, `Fakeworth`, …). |
| Phones | same | `352-555-01xx`. The 555-0100–0199 block is reserved for fiction. |
| Emails | same | `@example.com`, a reserved domain (RFC 2606). |
| Addresses | same | A random house number, a street from a fixed list of generic Florida nature names (`Heron Pond`, `Saw Palm`, …) and a real city or place name in that county. If one matches a real address, that is a coincidence, and no other data is attached to it. `within_city_limits` is random. |
| Parcel / permit numbers | same | `SIM-<CTY>-…` prefix, which is not a real format. |
| Contractor accounts | same | `SimBuild Contracting LLC (fictional)`, plus a fictional "legacy account" for the wrong-account case. |
| Prices | `contractor_sim/pricing.py` | Round, made-up numbers. They are not any real contractor's prices. |
| Jobs | `data/jobs/{train,heldout}.jsonl` | `python scripts/make_jobs.py --n 400 --seed 11` regenerates them byte-for-byte (`scripts/reproduce.py` checks this). |
| License records, registrations | `contractor_sim/tools/permits.py` | Fictional records ("(fictional record)"). No license numbers. |
| Customer messages | `contractor_sim/jobgen.py`, `contractor_sim/phrases.py` | Template phrases with deterministic "messiness" (lowercase, typos in filler words). |

## Synthetic scenarios (no records)

Higher difficulty adds generic office and permitting failure modes, labelled `source: "sim_scenario"` and
`confidence: "synthetic"`: a locked digitally sealed PDF, an HOA resubmission, a pool depth check failed at the steel
inspection, a voided inspection, an inspection result posted against another permit or address, an inspection type
missing from the permit, a mid-job change order, and a permit portal signed in to the wrong contractor account. These
are scenario descriptions written for the simulator. They contain no records, names, numbers, documents or prices from
any business.

## Public rules (cited)

### v1: `data/rules/fl_counties.json` (Marion, Alachua, Lake; 4 trades)

These are our research notes on public county permit rules. Public office phone numbers were replaced with
"(county phone line)" (SHA-256 `972be1e5e5f5266870375d97942beb05c9d91115900f41905e8f3e193edef4c4`, checked by a test).
Each county/trade section lists its own public `sources` (marionfl.org, growth-management.alachuacounty.us,
lakecountyfl.gov, and the Florida Statutes 553.79, 713.13, 713.135 and 515.27 on leg.state.fl.us). The sim never
fetches them, and it has no network code at all (a test checks for network imports).

`contractor_sim/rules.py` maps every enforced rule to the exact rules.json line it quotes (`source` = JSON path,
`source_text` / `quote` = verbatim text). Lines marked `UNVERIFIED` keep `confidence: "UNVERIFIED"` and are still used.

- **Marion pool inspections**: one step per phase in Marion's public lines (steel and shell bonding, underground
  plumbing, underground electrical, deck and equipotential bonding, safety barrier per F.S. 515.27, final electrical,
  final). The exact Marion inspection codes are unverified, so every step is `UNVERIFIED` and uses an `M-` code.
- Where a section has no line for a case, the sim borrows the closest public line and says so in `source`:

| Case | Borrowed from |
|---|---|
| Lake reroof/fence BF31 resubmittal rule | Lake pool `rejection_reasons` (same OPRS portal) |
| Marion fence inspection fail wording | Marion reroof `rejection_reasons` (same department) |
| "previous items uncorrected" re-inspection fail, all counties | Alachua pool `rejection_reasons[5]` |

### v2: `data/rules/fl_pool_extended.json` (14 more counties and 16 city AHJs; pool only)

This file is a compilation of public county and city permit pages: document lists, upload rules, submission steps and
portal names, revision/resubmittal, NOC and inspection procedure text, contractor registration, and state license-class
requirements. It holds no contacts, people, accounts, IDs or URLs, and every item is tagged
`"source": "public permit pages (compiled)"`. The items were not re-verified one by one for this release, so treat them
as simulator rules, not legal guidance.

- Counties: Hillsborough, Orange, Pinellas, Lee, Polk, Brevard, Volusia, Osceola, Sarasota, Leon, St. Lucie, Flagler, Pasco, Seminole.
- City AHJs: Tampa, Orlando, St. Petersburg, Clearwater, Fort Myers, Cape Coral, Lakeland, Melbourne, Palm Bay, Deltona, Daytona Beach, Kissimmee, North Port, Tallahassee, Port St. Lucie, Palm Coast.
- These pages publish no inspection codes, so the v2 counties use a generic pool sequence whose phase order follows the
  public Lake County pool list (`source: "sim_generic (…)"`, `confidence: "UNVERIFIED"`). They also use generic fail
  reasons (`source: "sim_generic"`). Where an authority does not itemize its residential package, the sim uses the
  statewide minimum and says so on each item (`note`).

## Privacy gate

`tests/test_no_private_data.py` scans every text file in the repo (data, code, docs, results; not `.git`/`.venv`) for:
US phone numbers outside 555-01xx, email domains other than example.com / example.invalid, and absolute home-directory
paths. If you set `CONTRACTOR_SIM_BLOCKLIST` to a private file of names, it also checks that none of those names
appear. The list is kept outside the repo on purpose, so the public tree never contains the names it guards against.
