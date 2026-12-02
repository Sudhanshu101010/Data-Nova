"""Lumina — AI data analyst.

Run:  python app.py     →  http://127.0.0.1:8000
"""

from __future__ import annotations

import os
import sys
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from analyst import llm
from analyst.loader import jsonable, load_dataframe
from analyst.profile import build_profile
from analyst.qa import answer_question

# The Windows console is not UTF-8 by default; keep the banner from crashing it.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
SAMPLES_DIR = ROOT / "samples"
MAX_DATASETS = 6


@dataclass
class Dataset:
    id: str
    name: str
    frame: pd.DataFrame
    profile: dict = field(default_factory=dict)


STORE: "OrderedDict[str, Dataset]" = OrderedDict()

SAMPLE_CATALOG = {
    "retail_sales": {
        "file": "retail_sales.csv",
        "title": "Retail sales — 18 months of orders",
        "description": "6,400 orders across products, regions and channels. Great for the “best seller” story.",
    },
    "saas_growth": {
        "file": "saas_growth.csv",
        "title": "SaaS growth — 24 months of MRR",
        "description": "Plan and region level signups, churn, MRR and NPS for a subscription business.",
    },
}

app = FastAPI(title="Lumina", docs_url="/api/docs", redoc_url=None)


def _register(name: str, frame: pd.DataFrame, notes: list[str]) -> dict:
    dataset_id = uuid.uuid4().hex[:12]
    profile = build_profile(frame, dataset_id, name, notes)
    STORE[dataset_id] = Dataset(id=dataset_id, name=name, frame=frame, profile=profile)
    while len(STORE) > MAX_DATASETS:
        STORE.popitem(last=False)
    return dataset_id


def _get(dataset_id: str) -> Dataset:
    dataset = STORE.get(dataset_id)
    if not dataset:
        raise HTTPException(status_code=404, detail="That dataset is no longer loaded. Please upload it again.")
    return dataset


@app.get("/api/status")
def status() -> dict:
    ai = llm.status()
    return {
        "app": "Lumina",
        "version": "1.0.0",
        "ai": ai,
        "mode": "open-source model" if ai["available"] else "analytics engine only",
    }


@app.get("/api/samples")
def samples() -> list[dict]:
    items = []
    for sample_id, meta in SAMPLE_CATALOG.items():
        path = SAMPLES_DIR / meta["file"]
        items.append({
            "id": sample_id,
            "title": meta["title"],
            "description": meta["description"],
            "available": path.exists(),
        })
    return items


@app.post("/api/samples/{sample_id}")
def load_sample(sample_id: str) -> dict:
    meta = SAMPLE_CATALOG.get(sample_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Unknown sample dataset.")
    path = SAMPLES_DIR / meta["file"]
    if not path.exists():
        raise HTTPException(status_code=404, detail="Sample file is missing from the samples folder.")
    loaded = load_dataframe(path.read_bytes(), path.name)
    dataset_id = _register(path.name, loaded.frame, loaded.notes)
    return STORE[dataset_id].profile


@app.post("/api/datasets")
async def upload(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if len(raw) > 40 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Please upload a file smaller than 40 MB.")
    try:
        loaded = load_dataframe(raw, file.filename or "dataset.csv")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    dataset_id = _register(file.filename or "dataset.csv", loaded.frame, loaded.notes)
    return STORE[dataset_id].profile


@app.get("/api/datasets/{dataset_id}/preview")
def preview(dataset_id: str, limit: int = 40) -> dict:
    dataset = _get(dataset_id)
    limit = max(1, min(limit, 200))
    frame = dataset.frame.head(limit)
    rows = []
    for record in frame.to_dict(orient="records"):
        rows.append({str(key): jsonable(value) for key, value in record.items()})
    return {"columns": [str(c) for c in frame.columns], "rows": rows, "total": len(dataset.frame)}


@app.post("/api/ask")
def ask(payload: dict) -> JSONResponse:
    dataset_id = payload.get("dataset_id")
    question = (payload.get("question") or "").strip()
    if not dataset_id or not question:
        raise HTTPException(status_code=400, detail="Both dataset_id and question are required.")
    if len(question) > 500:
        raise HTTPException(status_code=400, detail="Please keep the question under 500 characters.")

    dataset = _get(dataset_id)
    model = llm.pick_model(payload.get("model"))
    started = time.perf_counter()
    answer = answer_question(dataset.frame, dataset.profile, question, model=model)
    answer["question"] = question
    answer["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    answer["ai_available"] = llm.status()["available"]
    return JSONResponse(content=jsonable(answer))


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")


if __name__ == "__main__":
    port = int(os.environ.get("LUMINA_PORT", "8000"))
    print(f"\n  Lumina is starting on http://127.0.0.1:{port}\n")
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
