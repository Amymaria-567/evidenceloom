"""The second comparison: the platform after two changes, on questions that were not used before.

Changes since the first comparison (evaluation/end_to_end.py): a sentence that fails the support check is reworded once
and left out if it fails again, and yes-or-no questions have their own contradiction check.

Systems, all with the same local language model and the same search settings:
  closed-book, single-pass   the baselines, unchanged
  platform                   the platform as it is now. Its first draft is kept too, which shows what rewording changes.
  no-planning                every question is searched in the same general services
  verify-first               claims are verified before the answer is written, not after
  verify-first-no-conflict   the same without contradictions

Run: python -m evaluation.improved
 or: python -m research_platform.server --evaluate-improved      (the same, while the web page stays usable)
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace

import numpy as np

from evaluation import end_to_end as first
from research_platform.config import Settings
from research_platform.llm import LocalLLM, start_server
from research_platform.nlp import NLP
from research_platform.orchestrator import Orchestrator

SYSTEMS = ["closed-book", "single-pass", "platform", "no-planning", "verify-first", "verify-first-no-conflict"]
CHANGES = {"platform": {}, "no-planning": {"without": ("planning",)}, "verify-first": {"verify_first": True},
           "verify-first-no-conflict": {"verify_first": True, "without": ("contradictions",)}}


def questions(n: int = 20) -> list[dict]:
    """n from each set, none of which were in the first comparison."""
    old = {q["id"] for q in first.sample(20)}
    new = [q for q in first.sample(2 * n, seed=1) if q["id"] not in old]
    out = []
    for name in ("general", "medical"):
        for gold in ("yes", "no"):
            out.append([q for q in new if q["dataset"] == name and q["gold"] == gold][:n // 2])
    return [q for group in zip(*out) for q in group]       # in turns, so a run that is cut short is still balanced


def answer(q: dict, name: str, llm: LocalLLM, nlp: NLP, s: Settings, check=lambda *_: None) -> dict:
    if name not in CHANGES:
        return first.answer(q, name, llm, nlp, s, check)
    result = Orchestrator(replace(s, **CHANGES[name]), nlp, llm).run(q["question"], on_event=check, on_partial=check)
    row = {"answer": first.verdict(q["question"], result, llm), **first.described(q["question"], result)}
    report = result["report"]
    drafted = report.get("drafted", [])
    row.update(words=sum(len(x["text"].split()) for x in report["summary"]), dropped=len(report.get("dropped", [])),
               reworded=sum("first_text" in x for x in report["summary"]), quoted=sum("quoted" in x for x in report["summary"]),
               recited_supported=report.get("recited", 0), draft=first.evidence(drafted, result["graph"]),
               draft_words=sum(len(x["text"].split()) for x in drafted))
    if name == "platform":      # what the reader would have got without the check: the same draft, as it was written
        if row["reworded"] or row["dropped"] or row["quoted"]:
            before = {**result, "report": {**report, "summary": [{**x, "claims": [], "refs": [], "contested": False} for x in drafted], "references": []}}
            row["draft_answer"] = first.verdict(q["question"], before, llm)
        else:
            row["draft_answer"] = row["answer"]
    return row


def summary(rows: list[dict]) -> dict:
    out = {}
    for group in ("all", "general", "medical"):
        mine = [r for r in rows if group in ("all", r["dataset"]) and "error" not in r]
        rng, out[group] = np.random.default_rng(0), {}
        platform = {r["id"]: r for r in mine if r["system"] == "platform"}
        for name in SYSTEMS:
            some = [r for r in mine if r["system"] == name]
            if not some:
                continue
            right = np.array([r["answer"] == r["gold"] for r in some], float)
            boot = [rng.choice(right, len(right)).mean() for _ in range(5000)]
            total = sum(r["sentences"] for r in some)
            both = [(platform[r["id"]]["answer"] == r["gold"], r["answer"] == r["gold"]) for r in some if r["id"] in platform]
            out[group][name] = {
                "n": len(some), "right": int(right.sum()), "accuracy": float(right.mean()),
                "accuracy_ci": [float(np.percentile(boot, p)) for p in (2.5, 97.5)],
                "platform_only_right": sum(a and not b for a, b in both), "only_right": sum(b and not a for a, b in both),
                "sentences": total, "supported": sum(r["supported"] for r in some),
                "words": float(np.mean([sum(len(x["text"].split()) for x in r.get("items", [])) or len(r["text"].split()) for r in some])),
                "contested_answers": sum((r.get("statuses") or {}).get("contested", 0) > 0 for r in some),
                "seconds": float(np.mean([r["seconds"] for r in some]))}
            if name in CHANGES:
                out[group][name].update({k: sum(r[k] for r in some) for k in ("dropped", "reworded", "quoted", "recited_supported")},
                                        draft_sentences=sum(len(r["draft"]) for r in some),
                                        draft_supported=sum(x["supported"] for r in some for x in r["draft"]),
                                        draft_words=float(np.mean([r["draft_words"] for r in some])))
            if name == "platform":
                out[group][name]["draft_right"] = sum(r["draft_answer"] == r["gold"] for r in some)
    return out


def run(n: int, s: Settings, nlp: NLP, turn=nullcontext, check=lambda *_: None, paused: type = ()) -> None:
    first.run(n, s, nlp, turn, check, paused, "improved", questions(n), SYSTEMS, answer, summary)


if __name__ == "__main__":
    settings = Settings()
    server = start_server(settings)
    try:
        run(20, settings, NLP(settings))
    finally:
        if server:
            server.terminate()
