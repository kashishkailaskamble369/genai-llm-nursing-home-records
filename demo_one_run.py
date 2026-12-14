# ===================== LIVE DEMO: replay real runs (no API key, no internet) =====================
import json, pandas as pd
from pathlib import Path
import phase2_lib as L

OUT = Path("benchmark_outputs") / "phase2_outputs"     # where our results are saved
logs = sorted(OUT.glob("*.jsonl"))                              # gpt-5.4-mini logs (one per experiment)
runs = pd.concat([L.score_log(p) for p in logs], ignore_index=True)
print(f"Loaded {len(runs):,} scored runs from {len(logs)} experiment logs\n")

def show(r):
    """Print one run the way the audience should see it."""
    print("=" * 90)
    print(f"Question : {r['task_id']}   |   condition: {r['condition']}   |   records in prompt: {r['n_records']}")
    for c in (r["tool_calls"] or []):
        print(f"TOOL CALL: {json.dumps(c)[:300]}")
    print("MODEL WROTE (end of answer):")
    print("   ..." + str(r["response_text"])[-350:].replace("\n", "\n   "))
    print(f"\nCorrect answer: {r['gold']}   ->   model was {'RIGHT' if r['correct'] else 'WRONG'}")
    print("=" * 90 + "\n")

# ---------- DEMO 1: the faulty tool (Finding 4) ----------
fault = runs[runs.condition == "C0_fault"]
pick = fault[fault.task_id == "L1_count_006"]
show((pick if len(pick) else fault).iloc[0])

# ---------- DEMO 2: same question, big facility: reading alone vs. with the tool (Findings 2-3) ----------
big = runs[(runs.n_records >= 60) & (runs.answer_type == "int")]
big = pd.concat([big[big.level != "L5"], big[big.level == "L5"]])      # prefer ordinary count questions
wrong_read = big[(big.condition == "A0") & (~big.correct)]
for tool_cond in ["C0_forced", "C0_nudge", "C0"]:
    right_tool = big[(big.condition == tool_cond) & (big.correct) & (big.used_tool)]
    both = sorted(set(wrong_read.task_id) & set(right_tool.task_id))
    if both:
        tid = both[0]
        print(">>> Reading only:")
        show(wrong_read[wrong_read.task_id == tid].iloc[0])
        print(f">>> Same question, with the tool ({tool_cond}):")
        show(right_tool[right_tool.task_id == tid].iloc[0])
        break

# ---------- DEMO 3: the scoreboard ----------
runs["size"] = pd.cut(runs.n_records, [0, 10, 40, 100, 10_000], labels=["1-10", "11-40", "41-100", "100+"])
e2 = runs[runs.experiment.astype(str).str.startswith("E2") & (runs.condition != "C0_fault")]
main = (e2 if len(e2) else runs)
print("Source:", "the size experiment (E2 + E2X), same as the slides" if len(e2) else "all experiments")
main = main[main.condition.isin(["A0", "C0", "C0_nudge", "C0_forced"])]
print("Accuracy (%) by number of records in the prompt:")
print((main.pivot_table(index="condition", columns="size", values="correct", aggfunc="mean", observed=False) * 100).round(0))
print("\nHow often the model CHOSE the tool when it was optional (C0), per experiment:")
print((runs[runs.condition == "C0"].groupby("experiment").used_tool.mean() * 100).round(0).astype(int).astype(str) + "%")
if len(fault):
    print("Faulty tool: wrong number repeated in", f"{int(fault.tool_trust.sum())} of {int(fault.tool_trust.notna().sum())} runs")
