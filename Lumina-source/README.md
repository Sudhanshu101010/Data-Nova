# Lumina — AI data analyst

Drop in a spreadsheet, get the story. Lumina profiles any CSV/Excel file, writes the insights that
matter with the exact numbers behind them, renders charts that make the argument visually, and answers
follow-up questions with an **open-source model running locally on your machine**.

```
Dataset  →  typing & profiling  →  insights + charts  →  ask questions in plain English
                                              └── model plans the query → pandas computes → model explains
```

## Quick start

```bash
py -3 -m pip install -r requirements.txt
py -3 app.py
```

Open <http://127.0.0.1:8000>. On Windows you can also double-click `run.bat`.

> Note: use `py -3` (or `python3`) rather than plain `python` on Windows — a Python 2.7 install on the
> PATH shadowing Python 3 makes `python app.py` fail with `SyntaxError: Non-ASCII character`. `run.bat`
> detects a working Python 3 automatically.

The AI narrative needs a local model. It is optional — everything else (profiling, insights, charts,
computed answers) works without it:

```bash
ollama pull llama3.2:3b     # ~2 GB, runs on a laptop CPU
ollama serve                # usually already running in the background
```

`python tools/make_samples.py` regenerates the two bundled demo datasets.

## Why the answers can be trusted

The language model **never does arithmetic**. Every answer follows the same three steps:

1. **Plan.** The question is turned into a JSON plan — group by, metric, aggregation, filters. Clear
   questions (a named column, "total", "trend", "summary") go straight to a deterministic planner; open-ended
   phrasing is planned by the model, and its plan is rejected unless it matches the question.
2. **Compute.** `analyst/qa.py` validates every column, value and filter against the actual data, runs the
   plan with pandas, and builds the chart from the result set.
3. **Explain.** The model receives only the computed facts and turns them into prose. A guard rejects any
   narrative that introduces a number we did not compute. With no model running, a rule-based writer states
   the same facts.

Every chart carries its computation (`Show the math`), which is exactly what a reviewer, a client or an
investor will ask for.

## What is in the box

| Path | Role |
| --- | --- |
| `app.py` | FastAPI server: upload, sample datasets, ask, static files |
| `analyst/loader.py` | CSV/TSV/XLSX parsing, currency & date detection, column tidying |
| `analyst/profile.py` | Schema classification, KPIs, auto insights, chart specs |
| `analyst/qa.py` | Question planning, pandas execution, fact narration |
| `analyst/llm.py` | Ollama client (model discovery, JSON mode, graceful fallback) |
| `static/` | Dashboard UI (vanilla JS + Chart.js, no build step) |
| `samples/` | Demo datasets: 18 months of retail orders, 24 months of SaaS MRR |

## Demo script (2 minutes, for a pitch)

1. **Landing.** "Upload a spreadsheet, get the story" — point at `retail_sales.csv`.
2. **Overview.** KPI row → revenue, margin, records, top product. Then read the first insight card out
   loud: *the top product is 18% of revenue*.
3. **Charts.** Trend, top products, mix, distribution, correlation. Hover one value.
4. **Ask.** Type *“What is the most selling product in Europe?”* → answer, chart, table, and
   `Show the math` opens the exact plan that ran.
5. **Trust close.** "The model planned it, pandas computed it, and you can audit every number.
   And because the model is local, this works on data that legally can't leave the building."

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LUMINA_PORT` | `8000` | HTTP port |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama is listening |
| `LUMINA_MODEL` | auto-detected | Pin a specific local model |

Any open-source model in Ollama works: `llama3.2:3b`, `qwen2.5:3b`, `phi4`, `mistral`, `deepseek-r1`.
Bigger models plan better; 3B is enough for this pattern.

## Notes and limits

- Uploads stay in memory on this machine; nothing is sent to a third party. Restarting the server clears
  loaded datasets (max 6 at a time).
- Only the first sheet of an Excel workbook is read; `.xls` must be re-saved as `.xlsx` or CSV.
- Files over 250,000 rows are sampled to the first 250,000 (the UI reports it).
- A partially covered final month is excluded from growth comparisons so the number stays honest.
