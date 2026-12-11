# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Write tools.json (OpenAI function-calling schemas for every tool).

    python scripts/export_tools.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contractor_sim.env import write_tools_json  # noqa: E402

if __name__ == "__main__":
    print(write_tools_json())
