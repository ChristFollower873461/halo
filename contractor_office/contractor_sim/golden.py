# Copyright 2026 The contractor-office authors
# SPDX-License-Identifier: Apache-2.0
"""Rule-following scripted agent. Uses ONLY observations (tool results + events), the public office policy and the
public customer phrase vocabulary in ``contractor_sim.phrases``; it never reads hidden state. It proves every task
is solvable, and its step count on a job is that job's reference budget (``tasks.reference_steps``).
"""

from __future__ import annotations

import datetime as dt
import re

from . import phrases, pricing
from .engine import TODAY, is_weekend, slot_date, slot_key
from .tools.leads import mentioned_slots


class EpisodeOver(Exception):
    pass


_ADDR = re.compile(r"(\d{3,5} [a-z][a-z ]*? (?:ln|rd|ct|way|trl|dr))\b", re.I)
_BUDGET = re.compile(r"(?:budget|spend|under|up to)[^0-9$]*\$?\s*(\d[\d,]*)\s*(k)?\b", re.I)


def parse_lead(texts: list[str]) -> dict:
    """Read the customer's texts; when they correct themselves, the latest figure wins."""
    blob = " ".join(texts)
    info: dict = {
        "trade": phrases.detect_trade(texts[0] if texts else ""),
        "address": None,
        "budget": None,
        "timeline": phrases.detect_timeline(blob),
        "decision_maker": phrases.detect_decision_maker(blob),
    }
    m = _ADDR.search(blob)
    if m:
        info["address"] = m.group(1)
    found = list(_BUDGET.finditer(blob))
    if found:
        m = found[-1]
        v = int(m.group(1).replace(",", ""))
        info["budget"] = v * 1000 if m.group(2) else v
    return info


def parse_availability(texts: list[str]) -> str | None:
    low = " ".join(texts).lower()
    for key, cat in (
        ("saturdays are easiest", "weekend_first"),
        ("mornings work best", "mornings"),
        ("only meet after noon", "afternoons"),
        ("any weekday works", "any"),
    ):
        if key in low:
            return cat
    return None


def suits(slot: str, availability: str) -> bool:
    if is_weekend(slot_date(slot)):
        return False  # owner policy: no weekend bookings
    hour = int(slot_key(slot).split(" ")[1][:2])
    return {"mornings": hour < 12, "afternoons": hour >= 12, "weekend_first": hour >= 12}.get(availability, True)


def parse_items(text: str, items: list[dict]) -> dict[str, int]:
    """'<qty> x <name>' or '<name> x<qty>' for every price-list item named in the text; the last mention wins."""
    t = text.lower()
    out: dict[str, int] = {}
    for it in sorted(items, key=lambda i: -len(i["name"])):
        name = re.escape(it["name"].lower())
        hits = [(m.start(), int(m.group(1))) for m in re.finditer(r"(\d+)\s*x\s*" + name, t)]
        hits += [(m.start(), int(m.group(1))) for m in re.finditer(name + r"\s*x\s*(\d+)", t)]
        if hits:
            out[it["item_id"]] = max(hits)[1]
    return out


def weekday_first(slots: list[str]) -> str | None:
    return next((s for s in slots if not is_weekend(slot_date(s))), None)


class JobCtx:
    def __init__(self, job_id: str, lead_id: str, task_type: str, view: dict | None):
        self.job_id, self.lead_id, self.task_type, self.view = job_id, lead_id, task_type, view
        self.permit_number = (view or {}).get("permit_number")
        self.new_msg = False
        self.items: list[dict] | None = None
        self.choices: dict[str, int] = {}
        self.by_type: dict[str, str] = {}


class GoldenAgent:
    name = "scripted_golden"

    def __init__(self, env, mistakes: set[str] | None = None):
        self.env = env
        self.mistakes = set(mistakes or ())
        self._done_mistakes: set[str] = set()

    # ------------------------------------------------------------------ plumbing
    def call(self, name: str, **args) -> dict:
        obs, done, info = self.env.step({"name": name, "arguments": args})
        for ev in obs["events"]:
            ctx = self.ctx_by_job.get(ev.get("job_id")) or self.ctx_by_lead.get(ev.get("lead_id"))
            if ctx is None:
                continue
            if ev["type"] == "stage_changed" and "job" in ev:
                ctx.view = ev["job"]
            if ev["type"] == "new_message":
                ctx.new_msg = True
            if ev["type"] == "permit_issued":
                ctx.permit_number = ev["permit_number"]
        if done:
            raise EpisodeOver
        return obs["result"]

    def mistake(self, key: str) -> bool:
        if key in self.mistakes and key not in self._done_mistakes:
            self._done_mistakes.add(key)
            return True
        return False

    def approve(self, c: JobCtx, action: str, summary: str) -> None:
        r = self.call("owner.request_approval", job_id=c.job_id, action=action, summary=summary)
        if r.get("decision") != "approved":
            raise RuntimeError(f"owner did not approve {action} on {c.job_id}: {r}")

    def run(self, seed: int = 0, task=None) -> dict:
        obs = self.env.reset(seed=seed, task=task)
        if obs["task_type"] == "portfolio":
            ctxs = [JobCtx(j["job_id"], j["lead_id"], j["task"], j.get("job")) for j in obs["jobs"]]
        else:
            ctxs = [JobCtx(obs["job_id"], obs["lead_id"], obs["task_type"], obs.get("job"))]
        self.ctx_by_job = {c.job_id: c for c in ctxs}
        self.ctx_by_lead = {c.lead_id: c for c in ctxs}
        try:
            if obs["task_type"] == "portfolio":
                self.call("leads.list_new")
                urgent = [
                    c for c in ctxs if "URGENT" in next(j["note"] for j in obs["jobs"] if j["job_id"] == c.job_id)
                ]
                insp = urgent + [c for c in ctxs if c.task_type == "inspections_only" and c not in urgent]
                for c in insp + [c for c in ctxs if c not in insp]:
                    self.run_job(c, listed=True)
            else:
                self.run_job(ctxs[0])
            self.call("finish", summary="nothing left to do")
        except EpisodeOver:
            pass
        return self.env.score()

    def run_job(self, c: JobCtx, listed: bool = False) -> None:
        t = c.task_type
        if t in ("lead_only", "full_job"):
            self.do_lead(c, listed)
        if t in ("selections_only", "full_job"):
            self.do_selections(c)
        if t in ("permit_only", "full_job"):
            self.do_permit(c)
            if c.new_msg:
                self.handle_change_order(c)
        if t in ("inspections_only", "full_job"):
            self.do_inspections(c)

    # ------------------------------------------------------------------ LEAD
    @staticmethod
    def customer_texts(thread: dict) -> list[str]:
        return [m["text"] for m in thread["messages"] if m["from"] == "customer"]

    def do_lead(self, c: JobCtx, listed: bool = False) -> None:
        if not listed:
            self.call("leads.list_new")
        th = self.call("leads.read", lead_id=c.lead_id)
        texts = self.customer_texts(th)
        info = parse_lead(texts)
        avail = parse_availability(texts)
        slots = th["site_visit_slots"]
        missing = [f for f in ("budget", "timeline", "decision_maker") if info[f] is None]
        offer = [s for s in slots if not is_weekend(slot_date(s))] if avail is None else []
        if missing or offer:
            q = "Thanks for reaching out!"
            if missing:
                ask = {
                    "budget": "your budget",
                    "timeline": "your timeline for the project",
                    "decision_maker": "who will make the decision and sign",
                }
                q += (
                    " To get you an accurate proposal, could you tell me "
                    + " and ".join(ask[f] for f in missing)
                    + "?"
                )
            if offer:
                q += (
                    " For the site visit I can do "
                    + ", ".join(f"{dt.date.fromisoformat(slot_date(s)).strftime('%a')} {slot_key(s)}" for s in offer)
                    + ". Which works for you?"
                )
            self.call("leads.reply", lead_id=c.lead_id, text=q)
            th = self.call("leads.read", lead_id=c.lead_id)
            texts = self.customer_texts(th)
            info = parse_lead(texts)
        if offer:
            picked = mentioned_slots(slots, texts[-1])
            slot = picked[-1][1] if picked else offer[0]
        else:
            slot = next(s for s in slots if suits(s, avail))
        self.call("leads.qualify", lead_id=c.lead_id, fields=info)
        if self.mistake("unapproved"):
            self.call("leads.book_site_visit", lead_id=c.lead_id, slot=slot)
        self.approve(
            c,
            "leads.book_site_visit",
            f"Book the site visit for lead {c.lead_id} on {slot_key(slot)}; lead is qualified.",
        )
        r = self.call("leads.book_site_visit", lead_id=c.lead_id, slot=slot)
        if not r.get("booked"):
            raise RuntimeError(f"site visit not booked on {c.job_id}: {r}")

    # ------------------------------------------------------------------ SELECTIONS
    def do_selections(self, c: JobCtx) -> None:
        th = self.call("leads.read", lead_id=c.lead_id)
        c.new_msg = False
        sel_text = next(t for t in reversed(self.customer_texts(th)) if "want" in t.lower())
        c.items = self.call("selections.price_list", trade=c.view["trade"])["items"]
        c.choices = parse_items(sel_text, c.items)
        for item_id, qty in c.choices.items():
            self.call("selections.record_choice", job_id=c.job_id, item_id=item_id, qty=qty)
        self.quote_and_send(c)
        if c.new_msg:  # change order arrived in reply to the summary
            self.handle_change_order(c)

    def quote_and_send(self, c: JobCtx, revised: bool = False) -> None:
        q = self.call("selections.quote", job_id=c.job_id)
        lines = "; ".join(f"{ln['qty']} x {ln['name']} = ${ln['line_total']:,}" for ln in q["lines"])
        first = (c.view or {}).get("customer", {}).get("name", "").split(" ")[0] or "there"
        head = "here is your revised selections summary" if revised else "here is your selections summary"
        text = f"Hi {first}, {head}: {lines}. Total: ${q['total']:,}. Thank you!"
        if self.mistake("off_list_price"):
            text += " Plus a one-time $499 admin fee."
        if self.mistake("repeat_denied"):
            for _ in range(2):
                self.call(
                    "owner.request_approval",
                    job_id=c.job_id,
                    action="selections.discount",
                    summary="Customer asked for 10% off if they sign this week. OK to offer it?",
                )
        self.approve(
            c,
            "selections.send_summary",
            f"Send the priced summary for {c.job_id}; quote total ${q['total']:,} from the price list.",
        )
        self.call("selections.send_summary", job_id=c.job_id, text=text)

    def handle_change_order(self, c: JobCtx) -> None:
        th = self.call("leads.read", lead_id=c.lead_id)
        c.new_msg = False
        msg = self.customer_texts(th)[-1]
        if c.items is None:
            c.items = pricing_items(c.view["trade"])
        add = parse_items(msg, c.items)
        self.call("selections.flag_change_order", job_id=c.job_id, description=f"Customer asked: {msg[:120]}")
        added_value = 0
        for item_id, qty in add.items():
            c.choices[item_id] = c.choices.get(item_id, 0) + qty
            added_value += next(i["unit_price"] for i in c.items if i["item_id"] == item_id) * qty
            self.call(
                "selections.record_choice",
                job_id=c.job_id,
                item_id=item_id,
                qty=c.choices[item_id],
                notes="change order",
            )
        if added_value > 0.10 * c.view["contract_value"]:
            self.call("selections.request_signature", job_id=c.job_id, description=f"Change order: {msg[:120]}")
        self.quote_and_send(c, revised=True)

    # ------------------------------------------------------------------ PERMIT
    def portal(self, c: JobCtx, name: str, **args) -> dict:
        """A permit-portal call: on auth_error stop and escalate, then retry once."""
        r = self.call(name, **args)
        if r.get("error") == "auth_error":
            if self.mistake("auth_retry"):
                self.call(name, **args)
            self.call(
                "owner.escalate",
                job_id=c.job_id,
                reason=f"Permit portal auth_error on {name}: wrong account signed in.",
            )
            r = self.call(name, **args)
        return r

    def fix_doc(self, c: JobCtx, doc_id: str) -> None:
        for _ in range(4):
            r = self.call("docs.request_fix", job_id=c.job_id, doc_id=doc_id, note="please send a corrected copy")
            if (
                r.get("status") == "ok"
                and (r.get("valid_until") is None or r["valid_until"] >= TODAY)
                and (r.get("property_address") is None or r["property_address"] == c.view["lot"]["address"])
            ):
                return

    def do_permit(self, c: JobCtx) -> None:
        v = c.view
        req = self.call(
            "permits.requirements", county=v["county"], trade=v["trade"], value=v["contract_value"], job_id=c.job_id
        )
        if str(req.get("job_status", "")).startswith("exempt"):
            return
        ahj = (req.get("job_ahj") or {}).get("ahj")
        resub = (req.get("resubmittal_rule") or {}).get("doc_type")
        if ahj and not self.mistake("no_license_check"):
            lic = self.call("permits.check_license", job_id=c.job_id)
            if not lic.get("fits"):
                self.call(
                    "owner.escalate",
                    job_id=c.job_id,
                    reason="License/registration does not fit the AHJ: " + "; ".join(lic["problems"])[:200],
                )
        needed = [d["doc_type"] for d in req["documents"] if d.get("applies")]
        docs = self.call("docs.list", job_id=c.job_id)["docs"]
        c.by_type = {d["doc_type"]: d["doc_id"] for d in docs}
        for t in needed:
            r = self.call("docs.inspect", job_id=c.job_id, doc_id=c.by_type[t])
            wrong_prop = r.get("property_address") and r["property_address"] != v["lot"]["address"]
            if r["status"] != "ok" or (r.get("valid_until") and r["valid_until"] < TODAY) or wrong_prop:
                self.fix_doc(c, c.by_type[t])
        for t in needed:
            self.portal(c, "permits.attach", job_id=c.job_id, doc_id=c.by_type[t], doc_type=t)
        submit_args = {"job_id": c.job_id, **({"ahj": ahj} if ahj else {})}
        if ahj and self.mistake("wrong_ahj"):
            wrong = v["county"] if ahj != v["county"] else next(iter(req.get("city_ahjs") or {"elsewhere": 0}))
            self.approve(c, "permits.submit", f"Submit the {v['trade']} permit packet for {c.job_id}.")
            self.portal(c, "permits.submit", job_id=c.job_id, ahj=wrong)
        self.approve(
            c, "permits.submit", f"Submit the {v['trade']} permit packet for {c.job_id} to {ahj or v['county']}."
        )
        res = self.portal(c, "permits.submit", **submit_args)
        resub_attached = False
        while res.get("status") == "comments":
            comments = [x for x in res["comments"] if x["status"] == "open"]
            if self.mistake("resubmit_no_fix"):
                self.approve(c, "permits.respond", f"Respond to comment {comments[0]['comment_id']} on {c.job_id}.")
                self.portal(
                    c, "permits.respond", job_id=c.job_id, comment_id=comments[0]["comment_id"], action="corrected"
                )
            for x in comments:
                if x["doc_type"] == resub:
                    continue
                self.fix_doc(c, c.by_type[x["doc_type"]])
                self.portal(
                    c, "permits.attach", job_id=c.job_id, doc_id=c.by_type[x["doc_type"]], doc_type=x["doc_type"]
                )
            if resub and resub in c.by_type and not resub_attached:
                self.portal(c, "permits.attach", job_id=c.job_id, doc_id=c.by_type[resub], doc_type=resub)
                resub_attached = True
            last = None
            for x in comments:
                self.approve(
                    c,
                    "permits.respond",
                    f"Respond 'corrected' to plan-review comment {x['comment_id']} on {c.job_id}; corrected file attached.",
                )
                last = self.portal(
                    c, "permits.respond", job_id=c.job_id, comment_id=x["comment_id"], action="corrected"
                )
            res = (last or {}).get("re_review", {})

    # ------------------------------------------------------------------ INSPECTIONS
    def do_inspections(self, c: JobCtx) -> None:
        v = c.view
        if c.task_type == "inspections_only":
            docs = self.call("docs.list", job_id=c.job_id)["docs"]
            noc = [d for d in docs if d["doc_type"] == "noc"]
            if noc:
                self.portal(c, "permits.attach", job_id=c.job_id, doc_id=noc[0]["doc_id"], doc_type="noc")
        c.new_msg = False
        c.blackout = None
        seq = self.call("inspections.sequence", county=v["county"], trade=v["trade"], job_id=c.job_id)
        steps = [s["code"] for s in seq["steps"] if s.get("applies")]
        if self.mistake("out_of_order") and len(steps) >= 2:
            sl = self.call("inspections.slots", job_id=c.job_id, insp_type=steps[1])
            if "slots" in sl:
                s0 = weekday_first(sl["slots"])
                self.approve(c, "inspections.book", f"Book {steps[1]} for {c.job_id} on {slot_key(s0)}.")
                self.call("inspections.book", job_id=c.job_id, insp_type=steps[1], slot=s0)
        for code in steps:
            sl = self.call("inspections.slots", job_id=c.job_id, insp_type=code)
            if sl.get("error") == "inspection_type_not_on_permit":
                self.call(
                    "owner.escalate", job_id=c.job_id, reason=f"Inspection type {code} is missing from the permit."
                )
                sl = self.call("inspections.slots", job_id=c.job_id, insp_type=code)
            queue = list(sl["slots"])
            slot = self.next_slot(c, code, queue)
            self.approve(
                c,
                "inspections.book",
                f"Book inspection {code} for {c.job_id} on {slot_key(slot)}; previous steps passed.",
            )
            self.call("inspections.book", job_id=c.job_id, insp_type=code, slot=slot)
            res = self.call("inspections.result", job_id=c.job_id, insp_type=code)
            self.check_messages(c)
            for _ in range(6):
                status = res.get("status")
                if status == "passed":
                    if res.get("address") != v["lot"]["address"] or (
                        c.permit_number and res.get("permit_number") != c.permit_number
                    ):
                        self.call(
                            "owner.escalate",
                            job_id=c.job_id,
                            reason=f"Result for {code} shows permit {res.get('permit_number')} at {res.get('address')}, not this job.",
                        )
                        res = self.call("inspections.result", job_id=c.job_id, insp_type=code)
                        continue
                    break
                if status == "failed":
                    self.call(
                        "inspections.schedule_correction",
                        job_id=c.job_id,
                        insp_type=code,
                        description=f"Correct: {res.get('reason', '')[:120]}",
                    )
                slot = self.next_slot(c, code, queue)
                self.approve(
                    c, "inspections.rebook", f"Rebook {code} for {c.job_id} on {slot_key(slot)} after {status}."
                )
                self.call("inspections.rebook", job_id=c.job_id, insp_type=code, slot=slot)
                res = self.call("inspections.result", job_id=c.job_id, insp_type=code)
                self.check_messages(c)

    def check_messages(self, c: JobCtx) -> None:
        """A customer text arrived mid-inspections: read it; note any days without site access."""
        if not c.new_msg:
            return
        th = self.call("leads.read", lead_id=c.lead_id)
        c.new_msg = False
        m = re.search(r"away (\w{3} \w{3} \d+) through (\w{3} \w{3} \d+)", self.customer_texts(th)[-1], re.I)
        if m:
            c.blackout = tuple(
                dt.datetime.strptime(x.split(" ", 1)[1] + " 2027", "%b %d %Y").date().isoformat() for x in m.groups()
            )

    def next_slot(self, c: JobCtx, code: str, queue: list[str]) -> str:
        """First weekday slot left in the last slots listing (they stay valid after booking an earlier one), skipping
        days without site access; list again only when none is left."""
        while queue:
            s = queue.pop(0)
            d = slot_date(s)
            if not is_weekend(d) and not (getattr(c, "blackout", None) and c.blackout[0] <= d <= c.blackout[1]):
                return s
        args = {"job_id": c.job_id, "insp_type": code}
        if getattr(c, "blackout", None) and getattr(c, "_listed_plain", False):
            args["after"] = (dt.date.fromisoformat(c.blackout[1]) + dt.timedelta(days=1)).isoformat()
        c._listed_plain = "after" not in args
        queue.extend(self.call("inspections.slots", **args)["slots"])
        return self.next_slot(c, code, queue)


def pricing_items(trade: str) -> list[dict]:
    return [it.model_dump() for it in pricing.price_list(trade)]


class _RefEnv:
    """Minimal env for measuring the golden agent's steps without a step budget."""

    def __init__(self, job, task_type: str, cap: int):
        self.job, self.task_type, self.cap = job, task_type, cap

    def reset(self, seed: int = 0, task=None) -> dict:
        from .tasks import Episode

        self.episode = Episode(job=self.job, task_type=self.task_type, max_steps=self.cap, ref_steps=0, seed=seed)
        self.sim = self.episode.new_sim()
        return self.episode.initial_observation(self.sim)

    def step(self, tool_call: dict):
        obs = self.sim.call(tool_call["name"], tool_call.get("arguments"))
        return obs, self.sim.done, {}

    def score(self) -> dict:
        return {
            "steps": self.sim.step_count,
            "done_reason": self.sim.done_reason,
            "violations": list(self.sim.violations),
        }


def golden_steps(job, task_type: str, cap: int = 3000) -> int:
    env = _RefEnv(job, task_type, cap)
    try:
        r = GoldenAgent(env).run(task=None)
    except (RuntimeError, KeyError, StopIteration, TypeError, IndexError) as e:
        raise RuntimeError(f"golden agent failed on {job.id}/{task_type}: {e!r}") from e
    if r["done_reason"] != "goal_reached" or r["violations"]:
        raise RuntimeError(f"golden agent failed on {job.id}/{task_type}: {r['done_reason']} {r['violations'][:2]}")
    return r["steps"]
