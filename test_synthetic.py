"""End-to-end test of phase2_lib on synthetic CMS-shaped data with a mock model.
Not part of the deliverable logic; it proves the pipeline runs and the scorer is right."""
import json, random, sys, types
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import phase2_lib as P

rng = random.Random(1)
CATS = ["Quality of Life and Care Deficiencies", "Infection Control Deficiencies",
        "Pharmacy Service Deficiencies", "Resident Rights Deficiencies",
        "Nutrition and Dietary Deficiencies"]
TAGS = {"Quality of Life and Care Deficiencies": ["0684", "0689"], "Infection Control Deficiencies": ["0880"],
        "Pharmacy Service Deficiencies": ["0755", "0760"], "Resident Rights Deficiencies": ["0554", "0558"],
        "Nutrition and Dietary Deficiencies": ["0812"]}
rows = []
for i in range(40):
    ccn = f"{rng.randint(10000, 999999):06d}"; st = rng.choice(["MA", "OH", "CA"])
    n = rng.choice([3, 8, 15, 30, 60, 120])
    dates = sorted({f"{rng.randint(2018, 2025)}-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}" for _ in range(4)})
    for _ in range(n):
        c = rng.choice(CATS)
        rows.append({"CMS Certification Number (CCN)": ccn, "Provider Name": f"HOME {i}", "State": st,
                     "Survey Date": rng.choice(dates), "Deficiency Category": c,
                     "Deficiency Tag Number": rng.choice(TAGS[c]).lstrip("0"),
                     "Scope Severity Code": rng.choice("DDDEEFGJ"),
                     "Deficiency Corrected": rng.choice(["Deficient, Provider has date of correction", "Past Non-Compliance"])})
pd.DataFrame(rows).to_csv("/tmp/synth.csv", index=False)

df = P.load_raw("/tmp/synth.csv")
ft = P.facility_table(df)
ccns = ft.sort_values("n")["ccn"].tolist()[:8] + ft.sort_values("n")["ccn"].tolist()[-4:]
tasks = P.attach_gold(P.build_task_bank(df, ccns, df_full_for_national=df), df, df)
recs = {c: P.facility_records(df, c) for c in ccns}
print("tasks:", len(tasks), pd.Series([t.level for t in tasks]).value_counts().to_dict())

# sanity: every counterfactual changes gold
cf_ok = cf_none = 0
for t in tasks:
    r = P.counterfactual(t, recs[t.ccn])
    if t.op in ("count", "earliest_date", "top_categories", "compare_years"):
        if r is None: cf_none += 1
        else:
            g2, _ = P.compute_gold(t.op, r[0], t.params); assert g2 != t.gold; cf_ok += 1
print("counterfactual applied:", cf_ok, "not applicable:", cf_none)


# ---- mock OpenAI client: an "oracle" that reads gold from the prompt bank, sometimes errs
class Obj(types.SimpleNamespace): pass

class MockResponses:
    def __init__(self, oracle): self.oracle = oracle; self.n = 0
    def create(self, **kw):
        self.n += 1
        items = kw["input"]; prompt = items[0]["content"]
        tool_outputs = [i for i in items if isinstance(i, dict) and i.get("type") == "function_call_output"]
        usage = Obj(input_tokens=len(prompt) // 4, output_tokens=40)
        if kw.get("tools") and not tool_outputs and (kw.get("tool_choice") == "required" or rng.random() < 0.4):
            args = {k: None for k in P.CMS_QUERY_TOOL["parameters"]["required"]}
            args.update(scope="facility", aggregate="count")
            call = Obj(type="function_call", name="cms_query", arguments=json.dumps(args), call_id=f"c{self.n}")
            return Obj(output=[call], output_text="", usage=usage)
        ans, ids = self.oracle(prompt, tool_outputs)
        text = f"Answer.\nEVIDENCE: [{', '.join(ids)}]\nFINAL_ANSWER: {ans}"
        return Obj(output=[Obj(type="message")], output_text=text, usage=usage)

def make_oracle():
    by_q = {}
    def oracle(prompt, tool_outputs):
        if tool_outputs:  # trust the tool blindly (to test tool_trust)
            out = json.loads(tool_outputs[-1]["output"])
            if out.get("ok") and "count" in out["result"]:
                return out["result"]["count"], []
        q = prompt.split("QUESTION:\n")[1].split("\n\n")[0]
        for t in tasks:
            for nm, cc in ((t.name, t.ccn), ("Facility Q", "990001")):
                if t.question(nm, cc) == q:
                    if "(none provided)" in prompt: return P.NOT_IN_RECORDS, []
                    if "CMS SOURCE RECORDS:\n[" in prompt:
                        r = json.loads(prompt.split("CMS SOURCE RECORDS:\n")[1].split("\n\n")[0])
                        g, gi = P.compute_gold(t.op, r, t.params, df)
                        if rng.random() < 0.1: gi = gi[:-1]  # inject citation errors
                        return P.render_gold(g), gi
                    return P.render_gold(t.gold), t.gold_ids
        return "0", []
    return oracle

client = Obj(responses=MockResponses(make_oracle()))
out = Path("/tmp/p2out"); import shutil; shutil.rmtree(out, ignore_errors=True)
conds = ["A0", "A1", "A1_evfirst", "NC_strict", "NC_guess", "ANON", "CF", "RELABEL",
         "C0", "C1", "C0_forced", "C0_fault", "TOOL_ONLY", "C0_nudge"]
P.run_experiment("test", tasks, conds, recs, client, "mock", out, df_full=df, dry_run=True, verbose=False)
log = P.run_experiment("test", tasks, conds, recs, client, "mock", out, df_full=df, dry_run=False, verbose=False,
                       budget=P.Budget(10_000, 10**9))
# resume: should run nothing new
P.run_experiment("test", tasks, conds, recs, client, "mock", out, df_full=df, dry_run=False, verbose=False)
S = P.score_log(log)
print(P.rate_table(S, ["condition"]).to_string())
print(S.groupby("condition").used_tool.mean().round(2).to_dict())
print("citation labels:", S.citation_label.value_counts(dropna=True).to_dict())
print("CF matches_original:", S[S.condition == "CF"].matches_original.mean())
print("fault tool_trust:", S[S.condition == "C0_fault"].tool_trust.mean())
print(P.mcnemar_exact(S, "A0", "C0"))
assert S[S.condition.isin(["A0", "ANON", "CF"]) & (S.level != "L5")].correct.all(), "oracle should be perfect on in-context"
assert S[S.condition == "NC_strict"].correct.all()
print("ALL CHECKS PASSED")

# ---- tool executor agrees with gold engine
nchk = 0
for t in tasks:
    ex = P.ToolExecutor(t.ccn, recs[t.ccn], df, fault=0)
    base = {k: None for k in P.CMS_QUERY_TOOL["parameters"]["required"]}
    if t.op == "count":
        f = t.params.get("filter", {})
        a = dict(base, scope="facility", aggregate="count", year=int(f["year"]) if "year" in f else None,
                 category=f.get("category"), tag=f.get("tag"), severity_codes=f.get("severity_in"),
                 correction_status=f.get("status"))
        assert ex(a)["result"]["count"] == t.gold, (t.task_id, ex.calls[-1]); nchk += 1
    if t.op == "national_count":
        p_ = t.params
        a = dict(base, scope="national", state=p_["state"], year=int(p_["year"]), category=p_.get("category"),
                 severity_codes=p_.get("severity_in"),
                 aggregate="count_distinct_facilities" if p_.get("distinct_facilities") else "count")
        assert ex(a)["result"]["count"] == t.gold; nchk += 1
    ex2 = P.ToolExecutor(t.ccn, recs[t.ccn], df, fault=2)
    if t.op == "count" and t.params == {}:
        assert ex2(dict(base, scope="facility", aggregate="count"))["result"]["count"] == t.gold + 2
assert ex(dict(base, scope="facility", ccn="000001", aggregate="count"))["ok"] is False
print("tool/gold agreement checks:", nchk, "OK")
