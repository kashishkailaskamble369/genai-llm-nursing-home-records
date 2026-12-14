# Reading, Recalling, or Calling?
### How large language models answer questions over 419,000 nursing-home inspection records, and where they fail

**Kashish Kamble · [Yannick Tebuka](https://www.linkedin.com/in/tebuka-yannick-5b66a4206/) · [Tayyab Zahid](https://www.linkedin.com/in/tayyab-zahid-53a179152/)**
BUS 244A Gen AI Foundations for Business · Brandeis International Business School · Fall 2026

**[Read the paper (PDF)](paper/Reading_Recalling_or_Calling_paper.pdf)** · **[See the slides (PDF)](paper/Reading_Recalling_or_Calling_slides.pdf)** · **[Open the experiments notebook](phase2_behavioral_experiments.ipynb)**

---

## The question

Can you trust an AI assistant's answer when it reads structured records, and when does it fail?

CMS publishes every deficiency cited at every US nursing-home inspection: **418,947 records across 14,628 facilities**. An LLM can read a facility's records and answer "how many infection-control citations did this home get in 2024?" in seconds. Unlike free-text summaries, every answer here has **one exact correct value**, so we could grade every answer and every cited record **automatically with code**, with no human or AI judge.

We ran **1,590 automatically graded runs** with two OpenAI models (gpt-5.4-mini and GPT-5.4) under controlled conditions. Each experiment changes one thing at a time.

## What we found

| # | Finding | Evidence |
|---|---|---|
| 1 | **The model reads the records. It doesn't answer from memory** | With no records, it guessed right only 3 of 32 times, the chance level. When we secretly edited the records, **0 of 16** wrong answers fell back to the real, original value |
| 2 | **Accuracy collapses as the record list grows** | gpt-5.4-mini: **96%** correct with 1–10 records, **17%** with 150–400. And 83% of facilities have more than 10 records |
| 3 | **A query tool fixes it, but the model rarely uses it** | With a counting tool: 79–100% correct. Yet when the tool was optional, gpt-5.4-mini called it in only **8%** of runs, and GPT-5.4 never did. **One extra instruction sentence** raised accuracy on the largest facilities from 17% to 83% |
| 4 | **When the tool lies, the model believes it** | We made the tool report a count 2 higher than the truth. The models repeated the wrong number in **42 of 42** and **23 of 24** runs, even though the right records were in the prompt |
| 5 | **A bigger model reads better, but uses tools the same way** | GPT-5.4 got 75% right on the largest facilities (vs 8%), but still never chose the tool and still trusted the faulty one |

**In one line:** scale improves *reading*, not *judgment* about when to ask for help or when to doubt it.

![Accuracy collapses on long inputs; routing counts through the tool fixes it](figures/accuracy_by_context_size.png)

![A larger model reads long lists better](figures/larger_model_comparison.png)

## What this means for building AI assistants

1. **Compute with code.** Require the tool, or tell the model to use it, for any count. On the largest facilities, that takes accuracy from 17% to about 80%.
2. **Check tool outputs.** The model won't catch a tool error.
3. **Check citations automatically.** Cited records were exactly right only about 4 in 5 times.
4. **Answer first, then cite.** Asking for "evidence first" made citations worse.

---

## How we did it

**Phase 1: a 600-question benchmark** (`nursing_home_deficiencies.ipynb`)
- We picked 60 facilities by stratified sampling across citation-volume groups.
- We generated 600 questions in 6 families: counts, date lookups, year filters, category and tag filters, severity and correction status, multi-step comparisons, and written facility briefs. Each question has a **gold answer computed by code**.
- We validated every question automatically, then audited a stratified sample of 60 by hand. Along the way we found and fixed incomplete evidence sets.
- We recorded the dataset's SHA-256 fingerprint and a reproducibility manifest.
- A pilot with six prompt designs scored **59 of 59**. A perfect score couldn't tell the designs apart, so we changed the question from "how accurate?" to "**why and when** does it fail?"

**Phase 2: behavioral experiments** (`phase2_behavioral_experiments.ipynb` + `phase2_lib.py`)

| Experiment | Question | What we changed |
|---|---|---|
| **E1** Context reliance | Reading, or remembering? | No records · anonymized records · secretly edited records · relabeled categories |
| **E2** Tool use | When does the model skip the tool, and does it trust it? | Input size (4 groups) · optional, nudged, required or tool-only · a faulty tool (+2) |
| **E3** Difficulty | Where does accuracy break? | Question levels L1 (lookup) to L5 (needs the full dataset), plus unanswerable questions |
| **E4** Citations | What citation mistakes happen? | Answer-first vs evidence-first |
| **E5** Stability | Same prompt, same answer? | 5 repeats of identical prompts |
| **E6** Model size | Does a larger model behave differently? | The same E1 and E2 questions on GPT-5.4 |

**Design choices that keep it honest:**
- **Every answer is graded by code** against the gold answer, and so is every cited record.
- **A second, independent answer key.** Every gold answer is recomputed a second way.
- **Paired statistical tests.** We used exact McNemar tests on paired runs and report 95% confidence intervals.
- **Crash-safe runs.** Every run is logged, so a crash or a rerun never double-counts.
- **Budget caps** stop a run before it overspends.

## Limitations

- **One provider.** Two models, both from OpenAI, with reasoning set to "none".
- **Small groups.** Some comparisons rest on 12 to 24 questions per group.
- **Narrow tasks.** The tasks are counts, dates and categories from one public dataset.

**Next:** more model families and reasoning levels, to separate the effect of size from the effect of reasoning.

---

## Running it

```bash
pip install -r requirements.txt
```

1. **Get the data.** Download the CMS dataset into `data/` (see [`data/README.md`](data/README.md)).
2. **Check the pipeline, free.** `python test_synthetic.py` runs the whole Phase 2 pipeline on made-up data with a mock model. It makes no API calls and ends with `ALL CHECKS PASSED`.
3. **Build the benchmark.** Run `nursing_home_deficiencies.ipynb` (Phase 1). It writes the benchmark to `benchmark_outputs/`.
4. **Run the experiments.** Run `phase2_behavioral_experiments.ipynb` (Phase 2).
   - **Your API key is never saved.** The notebook asks for your OpenAI key in a hidden box and keeps it only in memory. It is never written to a file or the notebook.
   - **The full plan costs a few dollars.** Set `DRY_RUN = True` in the config cell to count the planned runs without calling the API.

The notebooks are saved with their outputs, so you can read every table and result on GitHub without running anything.

## Files

| File | What it is |
|---|---|
| [`paper/`](paper) | Final paper and slides (PDF) |
| [`nursing_home_deficiencies.ipynb`](nursing_home_deficiencies.ipynb) | Phase 1: data exploration, 600-question benchmark, validation, manual audit, pilot |
| [`phase2_behavioral_experiments.ipynb`](phase2_behavioral_experiments.ipynb) | Phase 2: experiments E1–E6, checks, final tables and figures |
| [`phase2_lib.py`](phase2_lib.py) | Question generation, prompts, the `cms_query` tool, the API runner, scoring and statistics |
| [`test_synthetic.py`](test_synthetic.py) | End-to-end test on synthetic data with a mock model (no API calls) |
| [`demo_one_run.py`](demo_one_run.py) | Prints one logged run in full: question, tool call and answer |
| [`figures/`](figures) | Charts from the experiments |
| [`data/README.md`](data/README.md) | Where to get the CMS data (not included: 165 MB) |

**Tools:** Python, OpenAI API (Responses API with function calling), pandas, statsmodels, Matplotlib, Jupyter
