"""Web interface. Run with: python -m research_platform.server"""
from __future__ import annotations

import html
import json
import re
import sys
import threading
import time
import uuid
import webbrowser
from contextlib import contextmanager
from typing import Literal
from pathlib import Path

import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from .config import Settings, quick_settings
from .agents import SynthesisAgent
from .llm import LLMError, LocalLLM, start_server
from .nlp import NLP
from .online import SERVICES, FreeLLM, status as online_status
from .orchestrator import VERSION, Orchestrator, to_markdown, traceability

app = FastAPI(title="EvidenceLoom")
settings = Settings()
nlp = NLP(settings)
jobs: dict[str, dict] = {}
_one_at_a_time = threading.Lock()
_labelling = threading.Lock()
_last_used = 0.0        # when somebody last asked a question. Opening the page does not count.
IDLE = 120              # seconds after a question before the evaluation goes on
_model_server = None
ADDRESS = "http://127.0.0.1:8000"


class Ask(BaseModel):
    question: str = Field(min_length=8, max_length=500)
    deep: bool = False
    background: bool = False        # a test run, which gives way to questions from the page
    model: str = "auto"             # "auto", "local" or the id of a free online service
    fresh: bool = False             # search again even if the same question has a recent report


def _ensure_model() -> None:
    """Start the language model if it is not running. Without it, reports quote sources."""
    global _model_server
    try:
        _model_server = start_server(settings) or _model_server
    except LLMError as e:
        print(f"Running without the language model: {e}")


def _warm_up() -> None:
    """Load the models before the first question, and let llama.cpp keep the quick-mode instructions."""
    with _one_at_a_time:
        _ensure_model()
        nlp.nli([("Models are loaded.", "Models are ready.")])
        nlp.embed(["Models are loaded."])
        llm = LocalLLM(settings)
        if llm.available():
            llm.stream("warm-up", SynthesisAgent.QUICK, "Question: Ready?", max_tokens=1)


class _Paused(Exception):
    """Stops background work because a question from the page is waiting."""


class _Cancelled(Exception):
    """Stops a question that the reader cancelled."""


_running: dict = {}     # what the models are busy with: id (None for the evaluation), question, background, since


def _busy(job_id: str | None, question: str, background: bool) -> None:
    _running.clear()
    _running.update(id=job_id, question=question, background=background, since=time.time())


def _wanted(*states: str) -> bool:
    return any(j["state"] in states and not j["background"] for j in list(jobs.values()))


def _give_way(*_) -> None:
    if _wanted("queued"):
        raise _Paused


def _work(job_id: str, question: str, deep: bool, model: str = "local") -> None:
    global _last_used
    job = jobs[job_id]
    if job["background"]:
        while _wanted("queued", "running"):
            time.sleep(.5)
    with _one_at_a_time:
        if job["state"] == "cancelled":
            return
        job["state"] = "running"
        _busy(job_id, question, job["background"])
        try:
            _ensure_model()
            llm = FreeLLM(settings, model, question, deep)
            orchestrator = Orchestrator(settings if deep else quick_settings(settings), nlp, llm)
            def check():
                if job["cancel"]:
                    raise _Cancelled
                if job["background"]:
                    _give_way()
            llm.interrupt = check       # also during a long answer, so that nobody waits for a background run
            def note(event):
                check()
                job["events"].append(event)
            def grow(part):
                check()
                job["partial"].update(part)
            result = orchestrator.run(question, note, job_id, grow)
            result["test"], result["picked"] = job["background"], llm.picked()
            orchestrator.save(result)
            job["state"] = "done"
        except _Paused:
            job.update(state="queued", events=[], partial={})
        except _Cancelled:
            job.update(state="cancelled")
        except LLMError as e:
            job.update(state="failed", error=str(e))
        except Exception as e:      # the page must learn that a background run ended
            job.update(state="failed", error=f"{type(e).__name__}: {e}")
            raise
        finally:
            _running.clear()
            if not job["background"]:
                _last_used = time.time()
    if job["state"] == "queued":
        time.sleep(1)
        _work(job_id, question, deep, model)


@contextmanager
def _evaluation_turn():
    """Runs only while no question from the page is waiting, running or just answered."""
    while True:
        while time.time() - _last_used < IDLE or any(j["state"] in ("queued", "running") for j in list(jobs.values())):
            time.sleep(1)
        with _one_at_a_time:
            if not any(j["state"] == "queued" for j in list(jobs.values())):
                _ensure_model()
                _busy(None, "a test for the paper", True)
                try:
                    yield
                finally:
                    _running.clear()
                return


def _evaluate(n: int, which: str) -> None:
    from importlib import import_module
    evaluate = import_module(f"evaluation.{which}").run
    _warm_up()
    while True:
        try:
            return evaluate(n, settings, nlp, _evaluation_turn, _give_way, _Paused)
        except Exception as e:      # it continues from the last saved answer
            print(f"The evaluation stopped ({type(e).__name__}: {e}) and starts again in 10 minutes.", flush=True)
            time.sleep(600)


def _unfinished() -> str | None:
    """An evaluation that was cut short, for example by a restart, goes on when the platform is opened again."""
    results = Path(__file__).parent.parent / "evaluation" / "results"
    return next((n for n in ("end_to_end", "improved") if (results / f"{n}.jsonl").exists() and not (results / f"{n}_summary.json").exists()), None)


@app.get("/")
def page() -> HTMLResponse:
    text = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(text.replace("EvidenceLoom", html.escape(settings.app_name)))


LABELS = Path(__file__).parent.parent / "evaluation" / "results"


class Label(BaseModel):
    id: str = Field(max_length=20)
    label: Literal["conflict", "agree", "neither"]


def _read_labels(name: str, empty):
    path = LABELS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else empty


@app.get("/label")
def label_page() -> HTMLResponse:
    """Where a person says which pairs of statements conflict, for the test of the contradiction check."""
    return HTMLResponse((Path(__file__).parent / "static" / "label.html").read_text(encoding="utf-8"))


@app.get("/api/labels")
def labels() -> dict:
    """The pairs in a mixed order and the labels so far. What the platform makes of a pair is not sent."""
    given = _read_labels("human_labels.json", {})
    return {"pairs": _read_labels("label_pairs.json", []), "labels": {k: v["label"] for k, v in given.items()}}


@app.post("/api/labels")
def save_label(new: Label) -> dict:
    with _labelling:
        if new.id not in {p["id"] for p in _read_labels("label_pairs.json", [])}:
            raise HTTPException(404, "no such pair")
        given = _read_labels("human_labels.json", {})
        given[new.id] = {"label": new.label, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
        part = LABELS / "human_labels.part"
        part.write_text(json.dumps(given, indent=1), encoding="utf-8")
        part.replace(LABELS / "human_labels.json")      # a crash can never leave half a file
    return {"done": len(given)}


@app.get("/api/status")
def status() -> dict:
    installed = (settings.models_dir / settings.llm_file).exists()
    return {"llm": installed or LocalLLM(settings).available(), "model": settings.llm_file, "online": online_status()}


def _saved(question: str, deep: bool, model: str = "auto") -> str | None:
    """The latest report on the same question in the same mode, if it is under a week old."""
    service = SERVICES[model]["name"] if model in SERVICES else "this computer"
    same = lambda q: re.sub(r"\W+", " ", q).lower().strip()
    for p in sorted(settings.runs_dir.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:200]:
        if time.time() - p.stat().st_mtime > 7 * 86400:
            break
        r = json.loads(p.read_text(encoding="utf-8"))
        if same(r["query"]) == same(question) and r.get("version") == VERSION and r["mode"] == "llm" \
                and (r.get("speed") == "deep") == deep and r["report"]["summary"] and (model == "auto" or r.get("service", "this computer") == service):
            return r["id"]
    return None


@app.post("/api/runs", status_code=202)
def start(ask: Ask) -> dict:
    global _last_used
    if not ask.background:
        _last_used = time.time()
    if not ask.fresh and not ask.background and (saved := _saved(ask.question, ask.deep, ask.model)):
        return {"id": saved, "saved": True}
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"state": "queued", "question": ask.question.strip(), "background": ask.background, "cancel": False, "events": [], "partial": {}, "error": None}
    threading.Thread(target=_work, args=(job_id, ask.question.strip(), ask.deep, ask.model), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    if job_id not in jobs:
        raise HTTPException(404, "This question was stopped because the platform was restarted. Please ask it again.")
    job = jobs[job_id]
    if job["state"] != "queued" or not _running:
        return job
    return {**job, "ahead": {**_running, "seconds": round(time.time() - _running["since"])}}


@app.post("/api/jobs/{job_id}/cancel")
def cancel(job_id: str) -> dict:
    """Stop a question: at once while it waits, and at its next step while it runs."""
    if job_id not in jobs:
        raise HTTPException(404, "no such job")
    jobs[job_id]["cancel"] = True
    if jobs[job_id]["state"] == "queued":
        jobs[job_id]["state"] = "cancelled"
    return {"state": jobs[job_id]["state"]}


def _load(run_id: str) -> dict:
    path = settings.runs_dir / f"{run_id}.json"
    if not re.fullmatch(r"[0-9a-f]{12}", run_id) or not path.exists():
        raise HTTPException(404, "no such run")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/runs")
def runs() -> list[dict]:
    files = sorted(settings.runs_dir.glob("*.json"), key=lambda p: -p.stat().st_mtime)[:200]
    out, seen = [], set()
    for p in files:
        r = json.loads(p.read_text(encoding="utf-8"))
        same = (r["query"].lower().strip(" ?"), r.get("speed", "deep"))
        if r.get("test") or same in seen:       # the newest report on a question is enough
            continue
        seen.add(same)
        cited_tables = sum(n["kind"] == "claim" and (n.get("place") or {}).get("kind") == "table" and
                           any(n["id"] in s["claims"] for s in r["report"]["summary"]) for n in r["graph"]["nodes"])
        # The newest 30, and after them the newest one whose answer uses a table, which the home page shows.
        if len(out) >= 30 and (not cited_tables or any(o["tables"] for o in out)):
            continue
        cited, _, total = traceability(r["report"])
        out.append({"id": r["id"], "query": r["query"], "mode": r["mode"], "speed": r.get("speed", "deep"),
                    "seconds": r["seconds"], "tables": cited_tables, "time": p.stat().st_mtime, "cited": cited, "written": total,
                    "sources": sum(n["kind"] == "source" for n in r["graph"]["nodes"]),
                    "contradictions": sum(e["kind"] == "contradicts" for e in r["graph"]["edges"])})
    return out


@app.get("/api/runs/{run_id}")
def run(run_id: str) -> dict:
    return _load(run_id)


@app.get("/api/runs/{run_id}/report.md")
def markdown(run_id: str) -> PlainTextResponse:
    return PlainTextResponse(to_markdown(_load(run_id)), media_type="text/markdown")


def main() -> None:
    show = "--open" in sys.argv
    try:
        requests.get(f"{ADDRESS}/api/status", timeout=5)
        print(f"The platform is already running at {ADDRESS}")
        if show:
            webbrowser.open(ADDRESS)
        return
    except requests.RequestException:
        pass
    if show:
        threading.Timer(3, webbrowser.open, [ADDRESS]).start()
    print(f"Open {ADDRESS} in your browser. Close this window to stop the platform.")
    asked = "end_to_end" if "--evaluate" in sys.argv else "improved" if "--evaluate-improved" in sys.argv else None
    if which := asked or _unfinished():
        n = int(sys.argv[sys.argv.index("--evaluate") + 1]) if "--evaluate" in sys.argv else 20
        threading.Thread(target=_evaluate, args=(n, which), daemon=True).start()
    else:
        threading.Thread(target=_warm_up, daemon=True).start()
    try:
        uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
    finally:
        if _model_server:
            _model_server.terminate()


if __name__ == "__main__":
    main()
