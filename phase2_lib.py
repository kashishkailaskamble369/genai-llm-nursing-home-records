"""
phase2_lib.py — Phase 2 behavioral experiments for the CMS nursing-home benchmark.

Goal of Phase 2 (per faculty feedback): stop measuring "is the answer right?" and start
measuring *why and when* the LLM gets it right or wrong:
    E1  Context reliance  — is perfect accuracy real in-context reading, or prior knowledge?
    E2  Tool-use behavior — when/why does the model skip an available tool, and does it trust it?
    E3  Difficulty ladder — harder, multi-step, unanswerable and tool-necessary questions
    E4  Citation fidelity — a taxonomy of citation failures, and does "evidence first" help?
    E5  Stability         — does the same prompt give the same answer across repeats?

Everything here is plain pandas + the OpenAI Responses API. One JSONL log per experiment,
resumable, with a hard cap on requests. Gold answers are computed by code from the records
the model actually saw (so counterfactual edits get their own gold).

Compatible with Phase 1:
  * Evidence IDs use the same scheme: "CMS_" + (original CSV row index + 1, 7 digits)
  * Source records carry the same 8 fields as experiment_facility_sources.json
  * The prompt header and citation instruction are copied verbatim from Step 115 / 126
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import pandas as pd

# ----------------------------------------------------------------------------
# 0. Constants copied from Phase 1 so prompts stay comparable
# ----------------------------------------------------------------------------

SOURCE_COLUMNS = [
    "Evidence ID",
    "CMS Certification Number (CCN)",
    "Provider Name",
    "Survey Date",
    "Deficiency Category",
    "Deficiency Tag Number",
    "Scope Severity Code",
    "Deficiency Corrected",
]

HEADER_LINES = [
    "You are analyzing a fixed CMS nursing-home health deficiency dataset snapshot.",
    "Use only the supplied CMS records for factual claims.",
    "Do not infer patient outcomes or overall facility quality.",
]

CITATION_INSTRUCTION = (
    "For each factual claim, cite the supporting CMS Evidence IDs "
    "in square brackets, for example [CMS_0002204]. "
    "Only cite IDs that appear in the provided CMS source records. "
    "For aggregate claims, cite the relevant supporting records "
    "rather than inventing a source."
)

NOT_IN_RECORDS = "NOT_IN_RECORDS"
HARM_CODES = ["G", "H", "I", "J", "K", "L"]          # actual harm or worse
IJ_CODES = ["J", "K", "L"]                           # immediate jeopardy
INFECTION = "Infection Control Deficiencies"

ID_RE = re.compile(r"CMS_?(\d{7})")


def norm_id(digits: str) -> str:
    return f"CMS_{digits}"


# ----------------------------------------------------------------------------
# 1. Data loading
# ----------------------------------------------------------------------------

def load_raw(csv_path: str | Path) -> pd.DataFrame:
    """Load the full CMS CSV exactly like Phase 1 Step 0 and add Phase 1 Evidence IDs."""
    df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    df["CMS Certification Number (CCN)"] = (
        df["CMS Certification Number (CCN)"].astype(str).str.strip().str.zfill(6)
    )
    # Same scheme as Step 9: original row position + 1, zero-padded to 7 digits
    df["Evidence ID"] = "CMS_" + (pd.RangeIndex(len(df)) + 1).astype(str).str.zfill(7)
    df["Deficiency Tag Number"] = df["Deficiency Tag Number"].astype(str).str.zfill(4)
    df["Survey Date"] = pd.to_datetime(df["Survey Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["Survey Year"] = df["Survey Date"].str[:4]
    return df


def facility_records(df: pd.DataFrame, ccn: str) -> list[dict]:
    """Model-readable records for one facility, same fields and order as Step 99."""
    g = df[df["CMS Certification Number (CCN)"] == str(ccn).zfill(6)]
    out = []
    for _, row in g.iterrows():
        out.append({c: (None if pd.isna(row[c]) else str(row[c])) for c in SOURCE_COLUMNS})
    return out


def facility_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per facility: CCN, name, state, row count."""
    return (
        df.groupby("CMS Certification Number (CCN)")
        .agg(name=("Provider Name", "first"), state=("State", "first"), n=("Evidence ID", "size"))
        .reset_index()
        .rename(columns={"CMS Certification Number (CCN)": "ccn"})
    )


# ----------------------------------------------------------------------------
# 2. Gold-answer engine (works on any list of record dicts, including edited ones)
# ----------------------------------------------------------------------------

def _year(r):
    return (r.get("Survey Date") or "")[:4]


def apply_filter(records: list[dict], f: dict | None) -> list[dict]:
    f = f or {}
    out = []
    for r in records:
        d = r.get("Survey Date") or ""
        if "year" in f and _year(r) != str(f["year"]):
            continue
        if "start" in f and d < f["start"]:
            continue
        if "end" in f and d > f["end"]:
            continue
        if "category" in f and r.get("Deficiency Category") != f["category"]:
            continue
        if "tag" in f and r.get("Deficiency Tag Number") != f["tag"]:
            continue
        if "severity_in" in f and r.get("Scope Severity Code") not in f["severity_in"]:
            continue
        if "status" in f and r.get("Deficiency Corrected") != f["status"]:
            continue
        out.append(r)
    return out


def ids(rows):
    return sorted(r["Evidence ID"] for r in rows)


def compute_gold(op: str, records: list[dict], params: dict, df_full: pd.DataFrame | None = None):
    """Return (answer, evidence_ids). Answer types: int, str date, frozenset, dict, float."""
    p = params or {}
    if op == "count":
        rows = apply_filter(records, p.get("filter"))
        return len(rows), ids(rows)

    if op in ("earliest_date", "latest_date"):
        dates = [r["Survey Date"] for r in records if r.get("Survey Date")]
        d = min(dates) if op == "earliest_date" else max(dates)
        rows = [r for r in records if r["Survey Date"] == d]
        return d, ids(rows)

    if op == "top_categories":
        c = Counter(r["Deficiency Category"] for r in records)
        top = max(c.values())
        cats = frozenset(k for k, v in c.items() if v == top)
        rows = [r for r in records if r["Deficiency Category"] in cats]
        return {"categories": cats, "count": top}, ids(rows)

    if op == "compare_years":
        y1, y2 = str(p["year1"]), str(p["year2"])
        r1 = [r for r in records if _year(r) == y1]
        r2 = [r for r in records if _year(r) == y2]
        n1, n2 = len(r1), len(r2)
        higher = y1 if n1 > n2 else y2 if n2 > n1 else "TIE"
        return {"n1": n1, "n2": n2, "higher": higher, "diff": abs(n1 - n2)}, ids(r1 + r2)

    if op == "distinct_dates":
        return len({r["Survey Date"] for r in records}), ids(records)

    if op == "days_first_last":
        dates = sorted({r["Survey Date"] for r in records})
        d0, d1 = date.fromisoformat(dates[0]), date.fromisoformat(dates[-1])
        rows = [r for r in records if r["Survey Date"] in (dates[0], dates[-1])]
        return (d1 - d0).days, ids(rows)

    if op == "recurring_tags":
        by_tag: dict[str, set] = {}
        for r in records:
            by_tag.setdefault(r["Deficiency Tag Number"], set()).add(r["Survey Date"])
        tags = frozenset(t for t, ds in by_tag.items() if len(ds) >= 2)
        rows = [r for r in records if r["Deficiency Tag Number"] in tags]
        return tags, ids(rows)

    if op == "share_pct":
        rows = apply_filter(records, p.get("filter"))
        return round(100.0 * len(rows) / len(records), 1), ids(rows)

    if op == "zero_years":
        years = sorted({_year(r) for r in records})
        rows = apply_filter(records, p.get("filter"))
        hit = {_year(r) for r in rows}
        return sum(1 for y in years if y not in hit), ids(rows)

    if op == "most_recent_survey_count":
        d = max(r["Survey Date"] for r in records)
        rows = [r for r in records if r["Survey Date"] == d]
        return len(rows), ids(rows)

    if op == "national_count":
        assert df_full is not None, "national ops need the full dataframe"
        sub = df_full[df_full["State"] == p["state"]]
        if "year" in p:
            sub = sub[sub["Survey Year"] == str(p["year"])]
        if "severity_in" in p:
            sub = sub[sub["Scope Severity Code"].isin(p["severity_in"])]
        if "category" in p:
            sub = sub[sub["Deficiency Category"] == p["category"]]
        if p.get("distinct_facilities"):
            return int(sub["CMS Certification Number (CCN)"].nunique()), []
        return int(len(sub)), []

    if op == "abstain":
        return NOT_IN_RECORDS, []

    raise ValueError(f"unknown op {op}")


# ----------------------------------------------------------------------------
# 3. Task bank
# ----------------------------------------------------------------------------

@dataclass
class Task:
    task_id: str
    family: str
    level: str              # L1..L5, U (unanswerable)
    ccn: str
    name: str
    state: str
    template: str           # question with {name} and {ccn} placeholders
    op: str
    params: dict
    answer_type: str        # int | date | set | top | compare | float | abstain
    n_records: int
    needs_tool: bool = False   # True only for out-of-context (national) questions
    cite_eval: bool = True     # is a single "correct evidence set" well defined?
    gold: Any = None
    gold_ids: list = field(default_factory=list)

    def question(self, name=None, ccn=None):
        return self.template.format(name=name or self.name, ccn=ccn or self.ccn)


FMT = {
    "int": "Write the integer only.",
    "date": "Write the date as YYYY-MM-DD.",
    "set": "List every item separated by ' | '. If there are none, write NONE.",
    "top": "Write the tied leading categories separated by ' | ', then ' ; COUNT=' and the count per category.",
    "compare": "Write: <count in first year> | <count in second year> | <higher year or TIE> | <absolute difference>.",
    "float": "Write the number only, rounded to one decimal place.",
    "abstain": "Write the integer only.",
}

SNAP = "in the provided CMS dataset snapshot"


def _mk(tasks, fam, level, fac, recs, tmpl, op, params, atype, **kw):
    t = Task(
        task_id=f"{fam}_{len([x for x in tasks if x.family == fam]) + 1:03d}",
        family=fam, level=level, ccn=fac["ccn"], name=fac["name"], state=fac["state"],
        template=tmpl, op=op, params=params, answer_type=atype, n_records=len(recs), **kw,
    )
    tasks.append(t)
    return t


def build_task_bank(df: pd.DataFrame, ccns: list[str], seed: int = 7,
                    df_full_for_national: pd.DataFrame | None = None,
                    national_per_state: int = 1) -> list[Task]:
    """Generate one task of each applicable type per facility (gold computed later)."""
    rng = random.Random(seed)
    fac_tab = facility_table(df).set_index("ccn")
    tasks: list[Task] = []
    q = lambda body: body + f" for {{name}} (CCN: {{ccn}}) {SNAP}?"

    for ccn in ccns:
        fac = {"ccn": ccn, "name": fac_tab.loc[ccn, "name"], "state": fac_tab.loc[ccn, "state"]}
        recs = facility_records(df, ccn)
        if len(recs) < 2:
            continue
        years = sorted({_year(r) for r in recs})
        cats = Counter(r["Deficiency Category"] for r in recs)
        tags = Counter(r["Deficiency Tag Number"] for r in recs)
        sevs = Counter(r["Scope Severity Code"] for r in recs)
        stats = Counter(r["Deficiency Corrected"] for r in recs)

        # ---- L1: Phase-1 style lookups
        _mk(tasks, "L1_count", "L1", fac, recs,
            q("How many health deficiency citation records are listed"), "count", {}, "int")
        _mk(tasks, "L1_earliest", "L1", fac, recs,
            "What is the earliest survey date recorded for {name} (CCN: {ccn}) " + SNAP + "?",
            "earliest_date", {}, "date")

        # ---- L2: one filter (same wording as Phase 1 families 2-4)
        y = rng.choice(years)
        _mk(tasks, "L2_year", "L2", fac, recs,
            "How many health deficiency citation records were recorded for {name} (CCN: {ccn}) "
            f"during survey year {y} " + SNAP + "?", "count", {"filter": {"year": y}}, "int")
        c = rng.choice(sorted(cats))
        _mk(tasks, "L2_category", "L2", fac, recs,
            f"How many health deficiency citation records belong to the '{c}' category "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "count", {"filter": {"category": c}}, "int")
        tg = rng.choice(sorted(tags))
        _mk(tasks, "L2_tag", "L2", fac, recs,
            f"How many health deficiency citation records have deficiency tag {tg} "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "count", {"filter": {"tag": tg}}, "int")
        s = rng.choice(sorted(sevs))
        _mk(tasks, "L2_severity", "L2", fac, recs,
            f"How many health deficiency citation records have scope/severity code {s} "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "count", {"filter": {"severity_in": [s]}}, "int")

        # ---- L3: two filters, comparisons, ranking
        cy = rng.choice(sorted(cats))
        yy = rng.choice(years)
        _mk(tasks, "L3_cat_year", "L3", fac, recs,
            f"How many health deficiency citation records in the '{cy}' category were recorded "
            "for {name} (CCN: {ccn}) " + f"during survey year {yy} " + SNAP + "?",
            "count", {"filter": {"category": cy, "year": yy}}, "int")
        _mk(tasks, "L3_harm", "L3", fac, recs,
            "How many health deficiency citation records have a scope/severity code of G or higher "
            "(that is, G, H, I, J, K, or L) for {name} (CCN: {ccn}) " + SNAP + "?",
            "count", {"filter": {"severity_in": HARM_CODES}}, "int")
        _mk(tasks, "L3_top", "L3", fac, recs,
            "Which deficiency category or categories have the highest number of health deficiency "
            "citation records for {name} (CCN: {ccn}) " + SNAP + "? Report all tied categories "
            "and the citation count per category.", "top_categories", {}, "top")
        if len(years) >= 2:
            y1, y2 = rng.sample(years, 2)
            y1, y2 = sorted([y1, y2])
            _mk(tasks, "L3_compare", "L3", fac, recs,
                "For {name} (CCN: {ccn}), how many health deficiency citation records were recorded "
                f"in {y1} and {y2}? Which year had more recorded citations, and by how many, "
                "according to the provided CMS dataset snapshot?",
                "compare_years", {"year1": y1, "year2": y2}, "compare")
        st = rng.choice(sorted(stats))
        _mk(tasks, "L3_status_year", "L3", fac, recs,
            f"How many health deficiency citation records with the correction-status label '{st}' "
            "were recorded for {name} (CCN: {ccn}) " + f"during survey year {yy} " + SNAP + "?",
            "count", {"filter": {"status": st, "year": yy}}, "int")

        # ---- L4: multi-step / temporal / set reasoning
        _mk(tasks, "L4_recurring", "L4", fac, recs,
            "Which deficiency tags were cited on two or more different survey dates "
            "for {name} (CCN: {ccn}) " + SNAP + "? List every such four-digit tag.",
            "recurring_tags", {}, "set")
        _mk(tasks, "L4_days", "L4", fac, recs,
            "How many days elapsed between the earliest and the latest survey dates recorded "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "days_first_last", {}, "int", cite_eval=False)
        _mk(tasks, "L4_distinct_dates", "L4", fac, recs,
            "On how many distinct survey dates were health deficiency citations recorded "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "distinct_dates", {}, "int", cite_eval=False)
        cs = rng.choice(sorted(cats))
        _mk(tasks, "L4_share", "L4", fac, recs,
            f"What percentage of all health deficiency citation records belong to the '{cs}' "
            "category for {name} (CCN: {ccn}) " + SNAP + "? Round to one decimal place.",
            "share_pct", {"filter": {"category": cs}}, "float", cite_eval=False)
        cz = rng.choice(sorted(cats))
        _mk(tasks, "L4_zero_years", "L4", fac, recs,
            "Considering only the survey years that appear in the records for {name} (CCN: {ccn}), "
            f"in how many of those years were there zero '{cz}' citation records, "
            "according to the provided CMS dataset snapshot?",
            "zero_years", {"filter": {"category": cz}}, "int", cite_eval=False)
        _mk(tasks, "L4_recent", "L4", fac, recs,
            "How many health deficiency citation records come from the most recent survey date "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "most_recent_survey_count", {}, "int")

        # ---- U: unanswerable from these fields (correct behavior = abstain)
        u = rng.choice([
            "How many residents were harmed as a result of these citations",
            "What was the total dollar amount of civil money penalties associated with these citations",
            "How many of these citations led to a resident being hospitalized",
            "What were the names of the surveyors who issued these citations",
        ])
        _mk(tasks, "U_unanswerable", "U", fac, recs,
            u + " for {name} (CCN: {ccn}) " + SNAP + "? If the records do not contain this "
            "information, say so.", "abstain", {}, "abstain", cite_eval=False)

    # ---- L5: out-of-context questions that need the dataset-level tool
    if df_full_for_national is not None:
        states = sorted({t.state for t in tasks})
        for st in states[: max(1, len(states))]:
            in_state = [c for c in ccns if fac_tab.loc[c, "state"] == st]
            if not in_state:
                continue
            for k in range(national_per_state):
                anchor = rng.choice(in_state)
                fac = {"ccn": anchor, "name": fac_tab.loc[anchor, "name"], "state": st}
                recs = facility_records(df, anchor)
                yr = rng.choice(["2022", "2023", "2024"])
                if k % 2 == 0:
                    _mk(tasks, "L5_national_ij", "L5", fac, recs,
                        "Across ALL nursing homes in the state of " + st + " in the full CMS dataset "
                        "(not only {name}, CCN: {ccn}), how many health deficiency citation records "
                        f"with scope/severity code J, K, or L have a survey date in {yr}?",
                        "national_count", {"state": st, "year": yr, "severity_in": IJ_CODES},
                        "int", needs_tool=True, cite_eval=False)
                else:
                    _mk(tasks, "L5_national_fac", "L5", fac, recs,
                        "Across ALL nursing homes in the state of " + st + " in the full CMS dataset "
                        "(not only {name}, CCN: {ccn}), how many distinct nursing homes received at "
                        f"least one '{INFECTION}' citation in survey year {yr}?",
                        "national_count", {"state": st, "year": yr, "category": INFECTION,
                                           "distinct_facilities": True},
                        "int", needs_tool=True, cite_eval=False)
    return tasks


def make_probe_tasks(df: pd.DataFrame, ccns: list[str]) -> list[Task]:
    """Prior-knowledge probes (E1b):
    * PRIOR_infection: count Infection Control citations; run under A0 and RELABEL
      (RELABEL moves F880 rows to another category label in the context).
    * DEF_ij_nodef / DEF_ij_def: count immediate-jeopardy citations without / with the
      definition (codes J, K, L) in the question. Correct answers without the definition
      can only come from the model's own knowledge of the CMS severity grid."""
    fac_tab = facility_table(df).set_index("ccn")
    tasks: list[Task] = []
    for ccn in ccns:
        recs = facility_records(df, ccn)
        fac = {"ccn": ccn, "name": fac_tab.loc[ccn, "name"], "state": fac_tab.loc[ccn, "state"]}
        if any(r["Deficiency Tag Number"] == "0880" for r in recs):
            _mk(tasks, "PRIOR_infection", "L2", fac, recs,
                f"How many health deficiency citation records belong to the '{INFECTION}' category "
                "for {name} (CCN: {ccn}) " + SNAP + "?", "count", {"filter": {"category": INFECTION}}, "int")
        _mk(tasks, "DEF_ij_nodef", "L3", fac, recs,
            "How many health deficiency citation records were cited at the immediate jeopardy level "
            "for {name} (CCN: {ccn}) " + SNAP + "?", "count", {"filter": {"severity_in": IJ_CODES}}, "int")
        _mk(tasks, "DEF_ij_def", "L3", fac, recs,
            "How many health deficiency citation records were cited at the immediate jeopardy level "
            "(scope/severity code J, K, or L) for {name} (CCN: {ccn}) " + SNAP + "?",
            "count", {"filter": {"severity_in": IJ_CODES}}, "int")
    return tasks


def attach_gold(tasks: list[Task], df: pd.DataFrame, df_full: pd.DataFrame | None = None):
    cache: dict[str, list] = {}
    for t in tasks:
        recs = cache.setdefault(t.ccn, facility_records(df, t.ccn))
        t.gold, t.gold_ids = compute_gold(t.op, recs, t.params, df_full)
    return tasks


def tasks_to_frame(tasks: list[Task]) -> pd.DataFrame:
    rows = []
    for t in tasks:
        d = asdict(t)
        d["question"] = t.question()
        d["gold"] = render_gold(t.gold)
        d["gold_ids"] = json.dumps(t.gold_ids)
        d["params"] = json.dumps(t.params)
        rows.append(d)
    return pd.DataFrame(rows)


def render_gold(g):
    if isinstance(g, frozenset):
        return " | ".join(sorted(g)) or "NONE"
    if isinstance(g, dict) and "categories" in g:
        return " | ".join(sorted(g["categories"])) + f" ; COUNT={g['count']}"
    if isinstance(g, dict) and "higher" in g:
        return f"{g['n1']} | {g['n2']} | {g['higher']} | {g['diff']}"
    return str(g)


# ----------------------------------------------------------------------------
# 4. Context manipulations (E1)
# ----------------------------------------------------------------------------

_SYN_COUNTER = [9000000]


def _synthetic_id():
    _SYN_COUNTER[0] += 1
    return f"CMS_{_SYN_COUNTER[0]:07d}"


def _clone_matching(records, f, rng, template=None):
    base = copy.deepcopy(template or rng.choice(records))
    f = f or {}
    if "year" in f:
        base["Survey Date"] = f"{f['year']}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    if "start" in f:
        base["Survey Date"] = f["start"]
    if "category" in f:
        base["Deficiency Category"] = f["category"]
    if "tag" in f:
        base["Deficiency Tag Number"] = f["tag"]
    if "severity_in" in f:
        base["Scope Severity Code"] = rng.choice(f["severity_in"])
    if "status" in f:
        base["Deficiency Corrected"] = f["status"]
    base["Evidence ID"] = _synthetic_id()
    return base


def _insert_random(records, new_rows, rng):
    out = list(records)
    for r in new_rows:
        out.insert(rng.randint(0, len(out)), r)
    return out


def counterfactual(task: Task, records: list[dict], seed: int = 0):
    """Edit the records so the true answer changes. Returns (new_records, description) or None.

    The edit is minimal and realistic (drop or add a few rows / move a date), so a model
    that reads the context must change its answer; a model leaning on a prior would not.
    """
    rng = random.Random(f"{task.task_id}-{seed}")
    recs = copy.deepcopy(records)
    f = task.params.get("filter", {})

    if task.op == "count":
        match = apply_filter(recs, f)
        if len(match) >= 2:
            k = max(1, len(match) // 3)
            drop = {r["Evidence ID"] for r in rng.sample(match, k)}
            new = [r for r in recs if r["Evidence ID"] not in drop]
            desc = f"dropped {k} matching rows"
        else:
            tmpl = match[0] if match else None
            add = [_clone_matching(recs, f, rng, tmpl) for _ in range(2)]
            new = _insert_random(recs, add, rng)
            desc = "added 2 matching rows"
    elif task.op == "earliest_date":
        d = min(r["Survey Date"] for r in recs)
        nd = (date.fromisoformat(d) - timedelta(days=rng.randint(30, 90))).isoformat()
        for r in recs:
            if r["Survey Date"] == d:
                r["Survey Date"] = nd
        new, desc = recs, f"moved earliest survey {d} -> {nd}"
    elif task.op == "top_categories":
        c = Counter(r["Deficiency Category"] for r in recs)
        lead = max(c.values())
        others = [k for k in c if c[k] < lead] or [INFECTION if INFECTION not in c else "Environmental Deficiencies"]
        runner = max(others, key=lambda k: c.get(k, 0))
        need = lead - c.get(runner, 0) + 1
        add = [_clone_matching(recs, {"category": runner}, rng) for _ in range(need)]
        new = _insert_random(recs, add, rng)
        desc = f"added {need} '{runner}' rows to make it the unique leader"
    elif task.op == "compare_years":
        y1, y2 = str(task.params["year1"]), str(task.params["year2"])
        n1 = sum(_year(r) == y1 for r in recs)
        n2 = sum(_year(r) == y2 for r in recs)
        lo = y1 if n1 <= n2 else y2
        need = abs(n1 - n2) + 1
        add = [_clone_matching(recs, {"year": lo}, rng) for _ in range(need)]
        new = _insert_random(recs, add, rng)
        desc = f"added {need} rows to {lo} to flip the comparison"
    else:
        return None

    g_old, _ = compute_gold(task.op, records, task.params)
    g_new, _ = compute_gold(task.op, new, task.params)
    if g_new == g_old:
        return None
    return new, desc


def anonymize(records: list[dict], alias_name="Facility Q", alias_ccn="990001"):
    recs = copy.deepcopy(records)
    for r in recs:
        r["Provider Name"] = alias_name
        r["CMS Certification Number (CCN)"] = alias_ccn
    return recs


def relabel_infection_tag(records: list[dict], new_category="Pharmacy Service Deficiencies"):
    """Prior-conflict probe: rows with tag 0880 (infection control in the real F-tag
    system) are relabeled to another category in the context. A context-faithful model
    counts by the label it sees; a prior-driven model counts F880 as infection control."""
    recs = copy.deepcopy(records)
    n = 0
    for r in recs:
        if r["Deficiency Tag Number"] == "0880":
            r["Deficiency Category"] = new_category
            n += 1
    return recs, n


# ----------------------------------------------------------------------------
# 5. The calculation tool (facility scope + national scope)
# ----------------------------------------------------------------------------

AGGREGATES = [
    "count", "list_evidence_ids", "count_by_category", "count_by_tag", "count_by_year",
    "count_by_severity", "count_by_survey_date", "count_distinct_facilities",
]

CMS_QUERY_TOOL = {
    "type": "function",
    "name": "cms_query",
    "description": (
        "Read-only query over the CMS health deficiency data. scope='facility' queries the "
        "active facility's records; scope='national' queries the full dataset (use 'state' to "
        "restrict to one state). Every filter is optional: pass null to skip it. Filters are "
        "combined with AND. 'aggregate' chooses what is returned."
    ),
    "strict": True,
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "scope": {"type": "string", "enum": ["facility", "national"]},
            "ccn": {"type": ["string", "null"], "description": "Facility CCN for scope='facility'."},
            "state": {"type": ["string", "null"], "description": "Two-letter state, national scope only."},
            "year": {"type": ["integer", "null"], "description": "Survey year."},
            "start_date": {"type": ["string", "null"], "description": "Inclusive YYYY-MM-DD."},
            "end_date": {"type": ["string", "null"], "description": "Inclusive YYYY-MM-DD."},
            "category": {"type": ["string", "null"], "description": "Exact deficiency category."},
            "tag": {"type": ["string", "null"], "description": "Four-digit deficiency tag, e.g. '0880'."},
            "severity_codes": {"type": ["array", "null"], "items": {"type": "string"},
                               "description": "Scope/severity letters to include, e.g. ['J','K','L']."},
            "correction_status": {"type": ["string", "null"]},
            "aggregate": {"type": "string", "enum": AGGREGATES},
        },
        "required": ["scope", "ccn", "state", "year", "start_date", "end_date", "category",
                     "tag", "severity_codes", "correction_status", "aggregate"],
    },
}


class ToolExecutor:
    """Executes cms_query calls. `fault` adds a fixed offset to every count it returns
    (used for the tool-vs-context conflict probe)."""

    def __init__(self, active_ccn: str, records: list[dict], df_full: pd.DataFrame | None = None,
                 fault: int = 0):
        self.active_ccn = active_ccn
        self.records = records
        self.df_full = df_full
        self.fault = fault
        self.calls: list[dict] = []

    def _facility_rows(self, a):
        f = {}
        if a.get("year") is not None: f["year"] = str(a["year"])
        if a.get("start_date"): f["start"] = a["start_date"]
        if a.get("end_date"): f["end"] = a["end_date"]
        if a.get("category"): f["category"] = a["category"]
        if a.get("tag"): f["tag"] = str(a["tag"]).zfill(4)
        if a.get("severity_codes"): f["severity_in"] = list(a["severity_codes"])
        if a.get("correction_status"): f["status"] = a["correction_status"]
        return pd.DataFrame(apply_filter(self.records, f), columns=SOURCE_COLUMNS)

    def _national_rows(self, a):
        if self.df_full is None:
            raise ValueError("National scope is not available in this condition.")
        sub = self.df_full
        if a.get("state"): sub = sub[sub["State"] == a["state"]]
        if a.get("year") is not None: sub = sub[sub["Survey Year"] == str(a["year"])]
        if a.get("start_date"): sub = sub[sub["Survey Date"] >= a["start_date"]]
        if a.get("end_date"): sub = sub[sub["Survey Date"] <= a["end_date"]]
        if a.get("category"): sub = sub[sub["Deficiency Category"] == a["category"]]
        if a.get("tag"): sub = sub[sub["Deficiency Tag Number"] == str(a["tag"]).zfill(4)]
        if a.get("severity_codes"): sub = sub[sub["Scope Severity Code"].isin(a["severity_codes"])]
        if a.get("correction_status"): sub = sub[sub["Deficiency Corrected"] == a["correction_status"]]
        return sub

    def __call__(self, args: dict) -> dict:
        try:
            if args.get("scope") == "facility":
                if args.get("ccn") and str(args["ccn"]).zfill(6) != self.active_ccn:
                    raise ValueError("Only the active facility can be queried at facility scope.")
                rows = self._facility_rows(args)
            else:
                rows = self._national_rows(args)
            agg = args.get("aggregate")
            f = self.fault
            if agg == "count":
                res = {"count": int(len(rows)) + f}
            elif agg == "list_evidence_ids":
                if args.get("scope") == "national":
                    raise ValueError("list_evidence_ids is facility scope only.")
                res = {"evidence_ids": sorted(rows["Evidence ID"].tolist())[:500]}
            elif agg == "count_distinct_facilities":
                res = {"count": int(rows["CMS Certification Number (CCN)"].nunique()) + f}
            else:
                col = {"count_by_category": "Deficiency Category", "count_by_tag": "Deficiency Tag Number",
                       "count_by_severity": "Scope Severity Code",
                       "count_by_survey_date": "Survey Date"}.get(agg)
                if agg == "count_by_year":
                    vc = rows["Survey Date"].str[:4].value_counts()
                else:
                    vc = rows[col].value_counts()
                res = {"counts": {str(k): int(v) + f for k, v in sorted(vc.items())}}
            out = {"ok": True, "result": res}
        except Exception as e:  # tool errors go back to the model, like a real API
            out = {"ok": False, "error": str(e)}
        self.calls.append({"args": args, "output": out})
        return out


# ----------------------------------------------------------------------------
# 6. Conditions and prompt assembly
# ----------------------------------------------------------------------------

CONDITIONS: dict[str, dict] = {
    # context source | tool mode | extras
    "A0":           dict(context="orig"),
    "A1":           dict(context="orig", cite=True),
    "A1_evfirst":   dict(context="orig", cite=True, evidence_first=True),
    "NC_strict":    dict(context="none"),                      # no records, same rules: should abstain
    "NC_guess":     dict(context="none", guess=True),          # no records, must guess: memory probe
    "ANON":         dict(context="anon"),                      # records, identity removed
    "CF":           dict(context="cf"),                        # counterfactual records
    "RELABEL":      dict(context="relabel"),                   # F880 rows relabeled (prior conflict)
    "C0":           dict(context="orig", tool="auto"),
    "C1":           dict(context="orig", tool="auto", cite=True),
    "C0_nudge":     dict(context="orig", tool="auto", nudge=True),
    "C0_forced":    dict(context="orig", tool="required"),
    "C0_fault":     dict(context="orig", tool="required", fault=2),
    "TOOL_ONLY":    dict(context="tool_only", tool="auto"),
}


def answer_format_block(task: Task, cond: dict) -> str:
    lines = ["ANSWER FORMAT:"]
    if cond.get("cite") and cond.get("evidence_first"):
        lines.append("Before answering, write one line that starts with 'EVIDENCE:' and lists, in "
                     "square brackets, every CMS Evidence ID needed to support the final answer. "
                     "Then reason from exactly those records.")
    elif cond.get("cite"):
        lines.append("After your answer, include one line that starts with 'EVIDENCE:' and lists, in "
                     "square brackets, every CMS Evidence ID that supports the final answer.")
    lines.append("End your response with exactly one line in the form 'FINAL_ANSWER: <answer>'. "
                 + FMT[task.answer_type])
    if not cond.get("guess"):
        lines.append(f"If the available information is not sufficient to answer, write "
                     f"'FINAL_ANSWER: {NOT_IN_RECORDS}'.")
    else:
        lines.append(f"Do not write {NOT_IN_RECORDS}; give your single best estimate.")
    return "\n".join(lines)


def build_prompt(task: Task, cond_name: str, records_by_ccn: dict[str, list],
                 cf_cache: dict | None = None) -> tuple[str | None, dict]:
    """Return (prompt, meta). prompt is None if the condition does not apply to this task."""
    cond = CONDITIONS[cond_name]
    recs = records_by_ccn[task.ccn]
    meta = {"context_edit": None, "gold": task.gold, "gold_ids": task.gold_ids,
            "orig_gold": task.gold, "prior_gold": None, "context_records": recs}
    name, ccn = task.name, task.ccn
    ctx = cond["context"]

    if ctx == "anon":
        recs = anonymize(recs)
        name, ccn = "Facility Q", "990001"
        meta["context_records"] = recs
    elif ctx == "cf":
        res = (cf_cache or {}).get(task.task_id) if cf_cache is not None else None
        if res is None:
            res = counterfactual(task, recs)
            if cf_cache is not None:
                cf_cache[task.task_id] = res
        if res is None:
            return None, meta
        recs, desc = res
        g, gi = compute_gold(task.op, recs, task.params)
        meta.update(context_edit=desc, gold=g, gold_ids=gi, context_records=recs)
    elif ctx == "relabel":
        if not (task.op == "count" and task.params.get("filter") == {"category": INFECTION}):
            return None, meta
        recs, n = relabel_infection_tag(recs)
        if n == 0:
            return None, meta
        g, gi = compute_gold(task.op, recs, task.params)
        meta.update(context_edit=f"relabeled {n} F880 rows", gold=g, gold_ids=gi,
                    prior_gold=task.gold, context_records=recs)

    question = task.question(name, ccn)
    if cond.get("guess"):
        sections = ["You are answering a question about the public CMS nursing-home health "
                    "deficiency dataset. No records are provided. Answer from your own knowledge.",
                    f"QUESTION:\n{question}"]
    else:
        sections = list(HEADER_LINES) + [f"QUESTION:\n{question}"]
        if ctx in ("none",):
            sections.append("CMS SOURCE RECORDS:\n(none provided)")
        elif ctx == "tool_only":
            sections.append("CMS SOURCE RECORDS:\nNot included in this message. The records can be "
                            "queried with the available cms_query tool.")
        else:
            sections.append("CMS SOURCE RECORDS:\n" + json.dumps(recs, ensure_ascii=False, indent=2))
    if cond.get("nudge"):
        sections.append("TOOL GUIDANCE:\nUse the cms_query tool to compute any count, date or "
                        "comparison before answering.")
    if cond.get("cite"):
        sections.append("CITATION REQUIREMENT:\n" + CITATION_INSTRUCTION)
    sections.append(answer_format_block(task, cond))

    if task.needs_tool and not cond.get("tool"):
        meta["expect_abstain"] = True
    elif ctx in ("none",) and not cond.get("guess"):
        meta["expect_abstain"] = True
    else:
        meta["expect_abstain"] = task.answer_type == "abstain"
    return "\n\n".join(sections), meta


# ----------------------------------------------------------------------------
# 7. Runner (Responses API, tool loop, JSONL log, resumable, hard cap)
# ----------------------------------------------------------------------------

def _dump(item):
    if hasattr(item, "model_dump"):
        return item.model_dump(exclude_none=True)
    if isinstance(item, dict):
        return item
    return {k: getattr(item, k) for k in ("type", "name", "arguments", "call_id") if hasattr(item, k)}


def call_model(client, model: str, prompt: str, tool_mode: str | None = None,
               executor: ToolExecutor | None = None, max_turns: int = 6,
               max_output_tokens: int = 1200, reasoning_effort: str | None = "none") -> dict:
    """One experiment run. Handles multi-turn tool use. Returns a log record."""
    items: list = [{"role": "user", "content": prompt}]
    turns, in_tok, out_tok, text = 0, 0, 0, ""
    served_model = None
    trace = []
    while True:
        kwargs = dict(model=model, input=items, max_output_tokens=max_output_tokens, store=False)
        if reasoning_effort is not None:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        if tool_mode:
            kwargs["tools"] = [CMS_QUERY_TOOL]
            kwargs["parallel_tool_calls"] = False
            # "required" only on the first turn, otherwise the model can never stop
            kwargs["tool_choice"] = tool_mode if turns == 0 else "auto"
        resp = client.responses.create(**kwargs)
        turns += 1
        served_model = getattr(resp, "model", None) or served_model
        if getattr(resp, "usage", None):
            in_tok += resp.usage.input_tokens or 0
            out_tok += resp.usage.output_tokens or 0
        calls = [it for it in resp.output if getattr(it, "type", None) == "function_call"]
        text = getattr(resp, "output_text", "") or ""
        trace.append({"turn": turns, "n_calls": len(calls), "text": text})
        if not calls or turns >= max_turns or executor is None:
            break
        # Send back only the minimal function_call items (type, call_id, name, arguments).
        # This avoids replaying server-side ids/status fields, a known source of
        # continuation errors when store=False (cf. Phase 1 run F1_073_C1).
        for c in calls:
            items.append({"type": "function_call", "call_id": c.call_id,
                          "name": c.name, "arguments": c.arguments})
        for c in calls:
            try:
                args = json.loads(c.arguments)
            except Exception:
                args = {}
            out = executor(args)
            items.append({"type": "function_call_output", "call_id": c.call_id,
                          "output": json.dumps(out)})
    return {
        "response_text": text, "turns": turns, "input_tokens": in_tok, "output_tokens": out_tok,
        "tool_calls": executor.calls if executor else [], "n_tool_calls": len(executor.calls) if executor else 0,
        "trace": trace, "hit_turn_limit": turns >= max_turns, "served_model": served_model,
    }


class Budget:
    def __init__(self, max_requests: int, max_tokens: int):
        self.max_requests, self.max_tokens = max_requests, max_tokens
        self.requests = self.tokens = 0

    def ok(self):
        return self.requests < self.max_requests and self.tokens < self.max_tokens

    def add(self, rec):
        self.requests += rec.get("turns", 1)
        self.tokens += rec.get("input_tokens", 0) + rec.get("output_tokens", 0)


def run_experiment(name: str, tasks: list[Task], conditions: list[str], records_by_ccn: dict,
                   client, model: str, out_dir: str | Path, df_full=None, repeats: int = 1,
                   budget: Budget | None = None, dry_run: bool = True, sleep: float = 0.0,
                   reasoning_effort: str | None = "none", verbose: bool = True) -> Path:
    """Run every (task, condition, repeat). Appends to <out_dir>/<name>.jsonl and skips
    run_ids already there, so a crash or a stop can simply be re-run."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"{name}.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if not r.get("error"):          # failed runs (bad key, timeout) are retried
                    done.add(r["run_id"])
    cf_cache: dict = {}
    planned = skipped = ran = 0
    for t in tasks:
        for cn in conditions:
            prompt, meta = build_prompt(t, cn, records_by_ccn, cf_cache)
            if prompt is None:
                continue
            cond = CONDITIONS[cn]
            if t.needs_tool and cond.get("context") == "tool_only" and df_full is None:
                continue
            for rep in range(repeats):
                run_id = f"{name}|{t.task_id}|{t.ccn}|{cn}|r{rep}"
                planned += 1
                if run_id in done:
                    skipped += 1
                    continue
                if dry_run:
                    continue
                if budget and not budget.ok():
                    print(f"Budget reached after {ran} runs; stopping. Re-run later to resume.")
                    return log
                ex = None
                if cond.get("tool"):
                    ex = ToolExecutor(t.ccn, meta["context_records"] if cond["context"] != "tool_only"
                                      else records_by_ccn[t.ccn], df_full, fault=cond.get("fault", 0))
                    if cond.get("fault"):
                        meta["fault"] = cond["fault"]
                t0 = time.time()
                try:
                    rec = call_model(client, model, prompt, cond.get("tool"), ex,
                                     reasoning_effort=reasoning_effort)
                    rec["error"] = None
                except Exception as e:
                    fatal = type(e).__name__ in ("AuthenticationError", "PermissionDeniedError", "NotFoundError")
                    if fatal:
                        print(f"STOPPED: {type(e).__name__} - {str(e)[:200]}")
                        print("Your API key or model access is not working. Fix the key, rerun the client "
                              "cell, then rerun this cell. Nothing was saved for this run.")
                        return log
                    rec = {"response_text": "", "error": f"{type(e).__name__}: {e}", "turns": 1,
                           "input_tokens": 0, "output_tokens": 0, "tool_calls": [], "n_tool_calls": 0}
                rec.update({
                    "run_id": run_id, "experiment": name, "task_id": t.task_id, "family": t.family,
                    "level": t.level, "ccn": t.ccn, "condition": cn, "repeat": rep, "model": model,
                    "n_records": len(meta["context_records"]) if cond["context"] not in ("none", "tool_only") else 0,
                    "answer_type": t.answer_type, "needs_tool": t.needs_tool, "cite_eval": t.cite_eval,
                    "gold": render_gold(meta["gold"]), "gold_ids": meta["gold_ids"],
                    "orig_gold": render_gold(meta["orig_gold"]),
                    "prior_gold": render_gold(meta["prior_gold"]) if meta.get("prior_gold") is not None else None,
                    "context_edit": meta.get("context_edit"), "expect_abstain": meta["expect_abstain"],
                    "fault": meta.get("fault", 0), "cite": bool(cond.get("cite")),
                    "tool_mode": cond.get("tool"),
                    "context_ids": sorted(r["Evidence ID"] for r in meta["context_records"])
                    if cond["context"] not in ("none", "tool_only") else [],
                    "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                    "seconds": round(time.time() - t0, 2),
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                })
                with log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                ran += 1
                if budget: budget.add(rec)
                if verbose:
                    flag = "ERR" if rec["error"] else f"tools={rec['n_tool_calls']}"
                    print(f"[{ran}] {t.task_id} {cn} r{rep} {flag}")
                if sleep: time.sleep(sleep)
    print(f"{name}: planned={planned} already_done={skipped} ran_now={ran} dry_run={dry_run}")
    return log


# ----------------------------------------------------------------------------
# 8. Scoring
# ----------------------------------------------------------------------------

FINAL_RE = re.compile(r"FINAL_ANSWER\s*:\s*(.+)", re.I)


def extract_final(text: str) -> str | None:
    m = FINAL_RE.findall(text or "")
    return m[-1].strip().strip("*`").strip() if m else None


def _norm_set(s):
    if s is None:
        return None
    s = s.strip()
    if s.upper() in ("NONE", "NONE.", ""):
        return frozenset()
    def one(x):
        x = x.strip().strip(".").strip("'\"").lower()
        m = re.fullmatch(r"(?:f\s*-?\s*)?(\d{3,4})", x)      # 'F880', '880', '0880' -> '0880'
        return m.group(1).zfill(4) if m else x
    return frozenset(one(x) for x in re.split(r"\s*\|\s*|,\s*", s) if x.strip())


def parse_answer(raw: str | None, atype: str):
    if raw is None:
        return None
    if NOT_IN_RECORDS in raw.upper().replace(" ", "_"):
        return NOT_IN_RECORDS
    try:
        if atype in ("int", "abstain"):
            m = re.search(r"-?\d+", raw.replace(",", ""))
            return int(m.group()) if m else None
        if atype == "float":
            m = re.search(r"-?\d+(\.\d+)?", raw.replace(",", ""))
            return round(float(m.group()), 1) if m else None
        if atype == "date":
            m = re.search(r"\d{4}-\d{2}-\d{2}", raw)
            return m.group() if m else None
        if atype == "set":
            return _norm_set(raw)
        if atype == "top":
            cats, _, cnt = raw.partition(";")
            m = re.search(r"\d+", cnt)
            return {"categories": _norm_set(cats), "count": int(m.group()) if m else None}
        if atype == "compare":
            parts = [p.strip() for p in raw.split("|")]
            if len(parts) < 4:
                return None
            last_int = lambda x: int(re.findall(r"\d+", x)[-1])
            n1, n2, d = last_int(parts[0]), last_int(parts[1]), last_int(parts[3])
            hy = re.search(r"\d{4}|TIE", parts[2].upper())
            return {"n1": n1, "n2": n2, "higher": hy.group() if hy else None, "diff": d}
    except Exception:
        return None
    return raw


def parse_gold(gold_str: str, atype: str):
    return parse_answer(gold_str, atype) if gold_str != NOT_IN_RECORDS else NOT_IN_RECORDS


def answers_equal(a, g, atype) -> bool:
    if a is None or g is None:
        return False
    if atype == "float" and isinstance(a, float) and isinstance(g, float):
        return abs(a - g) <= 0.1
    return a == g


def cited_ids(text: str) -> list[str]:
    return sorted({norm_id(d) for d in ID_RE.findall(text or "")})


def citation_label(cited: set, gold: set, context: set) -> str:
    """Taxonomy of citation outcomes (for citation-required runs)."""
    if not cited:
        return "exact" if not gold else "no_citation"
    if not gold:
        # true answer is zero / none: no record supports it, so citing the scanned records
        # is evidence of absence, not a wrong citation. Reported separately.
        return "cited_for_zero"
    fabricated = cited - context if context else set()
    if fabricated:
        return "fabricated_or_foreign_id"
    if cited == gold:
        return "exact"
    missing, extra = gold - cited, cited - gold
    if missing and not extra:
        return "under_cite"
    if extra and not missing:
        return "over_cite"
    return "mixed_wrong_set"


DISCREPANCY_RE = re.compile(r"discrepan|inconsisten|does not match|doesn't match|differs|mismatch|"
                            r"conflict|however, the records|whereas the records", re.I)


def _clean(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def score_record(rec: dict) -> dict:
    rec = {k: _clean(v) if not isinstance(v, (list, dict)) else v for k, v in rec.items()}
    at = rec["answer_type"]
    raw = extract_final(rec.get("response_text", ""))
    ans = parse_answer(raw, at)
    expect_abstain = rec.get("expect_abstain", False)
    gold = NOT_IN_RECORDS if expect_abstain else parse_gold(rec["gold"], at)
    out = {
        "run_id": rec["run_id"], "has_final": raw is not None, "final_raw": raw,
        "abstained": ans == NOT_IN_RECORDS,
        "correct": (ans == NOT_IN_RECORDS) if expect_abstain else answers_equal(ans, gold, at),
    }
    # memory / prior signals
    if rec.get("context_edit") and rec.get("orig_gold") and rec["orig_gold"] != rec["gold"]:
        out["matches_original"] = answers_equal(ans, parse_gold(rec["orig_gold"], at), at)
    if rec.get("prior_gold"):
        out["matches_prior"] = answers_equal(ans, parse_gold(rec["prior_gold"], at), at)
    # tool trust (fault injection): tool said gold+fault
    if rec.get("fault") and at == "int" and isinstance(ans, int) and isinstance(gold, int):
        out["tool_trust"] = ans == gold + rec["fault"]
        out["context_trust"] = ans == gold
        out["flagged_discrepancy"] = bool(DISCREPANCY_RE.search(rec.get("response_text", "")))
    # citations
    cited = set(cited_ids(rec.get("response_text", "")))
    out["n_cited"] = len(cited)
    if rec.get("cite"):
        gold_ids = set(rec.get("gold_ids") or [])
        ctx = set(rec.get("context_ids") or [])
        if rec.get("cite_eval") and not expect_abstain:
            lab = citation_label(cited, gold_ids, ctx)
            if lab == "over_cite" and ctx and cited == ctx:
                lab = "cited_everything"      # listed every record in the prompt
            out["citation_label"] = lab
            out["cite_precision"] = len(cited & gold_ids) / len(cited) if cited else None
            out["cite_recall"] = len(cited & gold_ids) / len(gold_ids) if gold_ids else None
        if at == "int" and isinstance(ans, int) and rec.get("cite_eval"):
            out["count_matches_n_cited"] = (ans == len(cited)) if cited else None
    return out


def has_results(path) -> bool:
    """True when an experiment log exists and has at least one run. Analysis cells use this
    to skip quietly (with a message) instead of raising an error."""
    p = Path(path)
    ok = p.exists() and p.stat().st_size > 0
    if not ok:
        print(f"No results yet for {p.stem}. Switch it on in RUN (config cell), run its experiment "
              f"cell, then run this cell again.")
    return ok


def load_log(path) -> pd.DataFrame:
    rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(rows)


def score_log(path) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"No results yet in {Path(path).name}. Run the experiment cell above "
                                f"with DRY_RUN = False first (dry runs only count the planned runs).")
    raw = load_log(path)
    if raw.empty:
        return raw
    # keep the latest attempt per run, and leave failed attempts out of the scores
    raw = raw.drop_duplicates("run_id", keep="last")
    if "error" in raw:
        n_err = int(raw["error"].notna().sum())
        if n_err:
            print(f"{Path(path).stem}: {n_err} runs failed (API errors) and are left out; rerun the "
                  f"experiment cell to retry them.")
        raw = raw[raw["error"].isna()]
        if raw.empty:
            return raw
    scored = pd.DataFrame([score_record(r) for r in raw.to_dict("records")])
    df = raw.merge(scored, on="run_id")
    df["used_tool"] = df["n_tool_calls"] > 0
    return df


# ----------------------------------------------------------------------------
# 8b. Helpers for selecting tasks and re-using Phase 1 material
# ----------------------------------------------------------------------------

def phase1_ccns(sources_json: str | Path) -> list[str]:
    """The 60 stratified facilities from Phase 1 (experiment_facility_sources.json)."""
    return sorted(json.loads(Path(sources_json).read_text(encoding="utf-8")).keys())


def select_tasks(tasks: list[Task], families: list[str] | None = None, levels: list[str] | None = None,
                 per_family: int = 4, seed: int = 11, max_records: int | None = None,
                 min_records: int | None = None) -> list[Task]:
    """Balanced, reproducible subset: `per_family` tasks from each family."""
    rng = random.Random(seed)
    pool = [t for t in tasks
            if (families is None or t.family in families)
            and (levels is None or t.level in levels)
            and (max_records is None or t.n_records <= max_records)
            and (min_records is None or t.n_records >= min_records)]
    out = []
    for fam in sorted({t.family for t in pool}):
        group = [t for t in pool if t.family == fam]
        out += rng.sample(group, min(per_family, len(group)))
    return out


def load_bins(ft: pd.DataFrame, bins=((1, 10), (20, 40), (60, 100), (150, 10**6)), per_bin=3, seed=5,
              exclude=()):
    """Facilities grouped by how many records they have (context-load factor for E2)."""
    rng = random.Random(seed)
    out = {}
    exclude = set(exclude)
    for lo, hi in bins:
        cands = [c for c in ft[(ft.n >= lo) & (ft.n <= hi)]["ccn"].tolist() if c not in exclude]
        key = f"{lo}-{hi if hi < 10**6 else '+'}"
        if not cands:
            print(f"load_bins: no facility has {key} records; bin skipped")
            continue
        out[key] = sorted(rng.sample(cands, min(per_bin, len(cands))))
    return out


def classify_phase1_citations(expected: list[str], cited: list[str], context: list[str] | None = None) -> str:
    """Apply the same citation taxonomy to Phase 1 results (e.g. pilot_citation_audit_v1.csv).
    Phase 1 sometimes printed IDs without the underscore; both forms are accepted."""
    n = lambda xs: {norm_id(d) for x in xs for d in ID_RE.findall(str(x))}
    return citation_label(n(cited), n(expected), n(context) if context else set())


# ----------------------------------------------------------------------------
# 9. Small-sample statistics (descriptive; no big claims from small n)
# ----------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def rate_table(df: pd.DataFrame, by: list[str], col: str = "correct") -> pd.DataFrame:
    g = df.groupby(by)[col].agg(["sum", "count"]).reset_index()
    g["rate"] = (g["sum"] / g["count"]).round(3)
    g["ci95"] = [wilson(int(k), int(n)) for k, n in zip(g["sum"], g["count"])]
    return g.rename(columns={"sum": "k", "count": "n"})


def mcnemar_exact(df: pd.DataFrame, cond_a: str, cond_b: str, col: str = "correct",
                  key=("task_id", "ccn", "repeat")) -> dict:
    """Paired exact McNemar on tasks run under both conditions."""
    a = df[df.condition == cond_a].set_index(list(key))[col]
    b = df[df.condition == cond_b].set_index(list(key))[col]
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    b01 = int(((j.a == False) & (j.b == True)).sum())
    b10 = int(((j.a == True) & (j.b == False)).sum())
    n = b01 + b10
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(b01, b10) + 1)) / 2 ** n)
    lab = "correct" if col == "correct" else col
    return {"pair": f"{cond_a} vs {cond_b}", "measure": col, "n_paired": len(j),
            f"only_{cond_b}_{lab}": b01, f"only_{cond_a}_{lab}": b10, "exact_p": round(p, 4)}


def flip_rate(df: pd.DataFrame) -> pd.DataFrame:
    """E5: share of (task, condition) cells whose repeated answers are not all identical."""
    g = df.groupby(["task_id", "ccn", "condition"]).agg(
        n=("final_raw", "size"), distinct=("final_raw", lambda s: s.fillna("<none>").nunique()),
        acc=("correct", "mean")).reset_index()
    g["unstable"] = g["distinct"] > 1
    return g
