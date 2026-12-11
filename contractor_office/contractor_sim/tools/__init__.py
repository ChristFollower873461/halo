# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Tool registry. One module per tool family; each registers ``ToolSpec``s with JSON-schema params.

Canonical names are ``family.method`` (e.g. ``permits.submit``). OpenAI/Halo function names cannot
contain dots, so schemas use ``family_method`` (``permits_submit``); both forms are accepted.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..engine import Sim


@dataclass
class ToolSpec:
    name: str  # canonical dotted name
    description: str
    params: dict[str, dict] = field(default_factory=dict)  # JSON-schema properties
    required: list[str] = field(default_factory=list)
    handler: Callable[..., dict] | None = None
    official: bool = False

    @property
    def schema_name(self) -> str:
        return self.name.replace(".", "_")

    def openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.schema_name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.params,
                    "required": list(self.required),
                    "additionalProperties": False,
                },
            },
        }


REGISTRY: dict[str, ToolSpec] = {}


def register(spec: ToolSpec) -> ToolSpec:
    REGISTRY[spec.name] = spec
    return spec


def tool(
    name: str, description: str, params: dict | None = None, required: list[str] | None = None, official: bool = False
):
    def deco(fn: Callable[..., dict]) -> Callable[..., dict]:
        register(ToolSpec(name, description, params or {}, required or [], fn, official))
        return fn

    return deco


def _coerce(value: Any, schema: dict) -> tuple[Any, str | None]:
    t = schema.get("type")
    if value is None:
        return value, None
    if t == "integer":
        if isinstance(value, bool):
            return value, "must be an integer"
        if isinstance(value, int):
            return value, None
        try:
            f = float(str(value).replace(",", "").replace("$", ""))
        except ValueError:
            return value, "must be an integer"
        if not math.isfinite(f) or f != int(f):
            return value, "must be an integer"
        return int(f), None
    if t == "string":
        if isinstance(value, (dict, list)):
            return value, "must be a string"
        return str(value), None
    if t == "object":
        if not isinstance(value, dict):
            return value, "must be an object"
        return value, None
    return value, None


def dispatch(sim: Sim, name: str, args: dict) -> dict:
    spec = REGISTRY.get(name)
    if spec is None:
        return {"error": "unknown_tool", "detail": f"no tool named {name!r}", "available": sorted(REGISTRY)}
    bound: dict[str, Any] = {}
    for k, v in args.items():
        if k not in spec.params:
            return {
                "error": "bad_arguments",
                "detail": f"{name}: unknown argument {k!r}; arguments are {sorted(spec.params)}",
            }
        v2, err = _coerce(v, spec.params[k])
        if err:
            return {"error": "bad_arguments", "detail": f"{name}: {k} {err}"}
        enum = spec.params[k].get("enum")
        if enum and v2 not in enum:
            return {"error": "bad_arguments", "detail": f"{name}: {k} must be one of {enum}, got {v2!r}"}
        bound[k] = v2
    for r in spec.required:
        if bound.get(r) in (None, ""):
            return {"error": "bad_arguments", "detail": f"{name}: missing a required argument: {r!r}"}
    return spec.handler(sim, **bound)


def list_new_all(office) -> dict:
    """leads.list_new across every job in the office (portfolio inbox)."""
    found = []
    for s in office.sims:
        found += REGISTRY["leads.list_new"].handler(s)["leads"]
    return {"leads": found}


def openai_tools() -> list[dict]:
    return [REGISTRY[n].openai_schema() for n in sorted(REGISTRY)]


# populate the registry
from . import docs, finish, inspections, leads, owner, permits, selections  # noqa: E402,F401
