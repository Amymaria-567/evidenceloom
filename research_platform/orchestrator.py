"""Runs the agents in order and searches again when verification finds gaps."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from typing import Any, Callable

from .agents import CitationAgent, PlanningAgent, SearchAgent, SynthesisAgent, VerificationAgent
from .config import Settings, quick_settings
from .graph import ResearchGraph
from .llm import LocalLLM, start_server
from .nlp import NLP


VERSION = 2     # raised when answers change enough that saved reports should not stand in for new ones


class Orchestrator:
    def __init__(self, settings: Settings | None = None, nlp: NLP | None = None,
                 llm: LocalLLM | None = None, providers: dict | None = None, use_llm: bool = True):
        self.s = settings or Settings()
        self.nlp = nlp or NLP(self.s)
        if llm is None and use_llm:
            llm = LocalLLM(self.s)
        self.llm = llm if llm and llm.available() else None
        self.planner = PlanningAgent(self.s, self.nlp, self.llm)
        self.searcher = SearchAgent(self.s, self.nlp, None if self.s.quick else self.llm, providers)
        self.verifier = VerificationAgent(self.s, self.nlp)
        self.writer = SynthesisAgent(self.s, self.llm)
        self.citer = CitationAgent(self.s, self.nlp)

    def run(self, query: str, on_event: Callable[[dict], None] | None = None,
            run_id: str | None = None, on_partial: Callable[[dict], None] | None = None) -> dict[str, Any]:
        """Research a question. on_partial gets the evidence, then the growing text, in quick mode."""
        start = time.time()
        events: list[dict] = []
        first_call = len(self.llm.calls) if self.llm else 0

        def log(agent: str, message: str) -> None:
            event = {"t": round(time.time() - start, 1), "agent": agent, "message": message}
            events.append(event)
            if on_event:
                on_event(event)

        if self.llm is not None and hasattr(self.llm, "on_note"):
            self.llm.on_note = lambda message: log("synthesis", message)
        graph = ResearchGraph(query)
        subquestions = self.planner.plan(graph)
        log("planning", f"Split the question into {len(subquestions)} sub-question{'s' * (len(subquestions) != 1)}.")
        log("search", "Using " + ", ".join(graph.node("Q")["providers"]) + ".")
        queries = {sq: graph.node(sq)["search_query"] for sq in subquestions}
        rounds = []
        for round_no in range(1, self.s.max_rounds + 1):
            self.searcher.retrieve(graph, queries, round_no, log)
            log("search", f"Round {round_no}: {len(graph.nodes('source'))} sources in the graph.")
            for sq in queries:
                self.searcher.extract(graph, sq, log)
            log("search", f"Round {round_no}: {len(graph.nodes('claim'))} claims extracted.")
            if self.s.quick and on_partial:
                on_partial({"evidence": self._evidence(graph, self.writer.pick(graph, self.nlp)[:4])})
            if self.s.quick and graph.nodes("claim"):       # the reader gets the answer first, and then the checks
                if self.s.verify_first:
                    self.verifier.verify(graph)
                claims = self.writer.pick(graph, self.nlp)
                draft = self.writer.write_quick(graph, claims, on_partial and (lambda t: on_partial({"text": t})))
                log("synthesis", f"Wrote {len(draft['summary'])} sentences.")
                if on_partial:
                    on_partial({"text": " ".join(s["text"] for s in draft["summary"]), "checking": True})
            if not (self.s.quick and self.s.verify_first):
                self.verifier.verify(graph)
            gaps = self.verifier.gaps(graph)
            agree, conflict = len(list(graph.edges("corroborates"))), len(list(graph.edges("contradicts")))
            log("verification", f"{agree} agreements, {conflict} contradictions, {len(gaps)} gaps.")
            rounds.append({"round": round_no, "queries": queries, "sources": len(graph.nodes("source")),
                           "claims": len(graph.nodes("claim")), "corroborates": agree,
                           "contradicts": conflict, "gaps": gaps})
            if not gaps or round_no == self.s.max_rounds:
                break
            queries = self.planner.follow_up(graph, gaps)
            log("orchestrator", f"Searching again for {len(queries)} sub-questions with gaps.")
        report = {"summary": [], "sections": [], "references": [], "removed": []}
        rewrite = self.writer.rewrite if self.llm and "rewriting" not in self.s.without else None
        if graph.nodes("claim"):
            if self.s.quick:
                report = self.citer.check(graph, draft, rewrite=rewrite)
                report["evidence"] = claims
            else:
                report = self.citer.check(graph, self.writer.write(graph), rewrite=rewrite)
                log("synthesis", f"Wrote {len(report['sections'])} sections.")
            changed = [s for s in report["summary"] + [s for x in report["sections"] for s in x["sentences"]] if "first_text" in s]
            log("citation", f"Checked citations to {len(report['references'])} sources."
                + (f" Reworded {len(changed)} and left out {len(report['dropped'])} sentences that their source did not support."
                   if changed or report["dropped"] else ""))
        else:
            log("synthesis", "No relevant evidence was found, so no report was written.")
        for key in ("_judged", "_sides"):
            graph.node("Q").pop(key, None)
        found = self._tables(graph)
        for source in graph.nodes("source"):      # the claims keep the rows that were used
            graph.node(source).pop("tables", None)
        calls = self.llm.calls[first_call:] if self.llm else []
        wrote = calls[-1] if calls else {}
        return {"id": run_id or uuid.uuid4().hex[:12], "query": query,
                "mode": "llm" if self.llm else "rule-based", "speed": "quick" if self.s.quick else "deep",
                "model": wrote.get("model") or (self.s.llm_file if self.llm else None),
                "service": wrote.get("service") or ("this computer" if self.llm else None), "llm_calls": calls,
                "seconds": round(time.time() - start, 1), "rounds": rounds, "events": events,
                "version": VERSION, "tables": found, "report": report, "graph": graph.to_dict()}

    @staticmethod
    def _tables(graph: ResearchGraph) -> list[dict[str, Any]]:
        """The tables and captions that fit the question, with the rows that did, whether or not they were used."""
        claim = {(graph.source_of(c), json.dumps(graph.node(c)["place"])): c for c in graph.nodes("claim") if graph.node(c).get("place")}
        out: dict[tuple, dict[str, Any]] = {}
        for source, place, _ in graph.node("Q").pop("_tables", []):
            entry = out.setdefault((source, place["label"], place["caption"]), {
                "source": source, "kind": place["kind"], "label": place["label"], "caption": place["caption"],
                "columns": place["columns"], "rows": []})
            row = {"row": place["row"], "cells": place["cells"], "claim": claim.get((source, json.dumps(place)))}
            if row not in entry["rows"]:
                entry["rows"].append(row)
        return list(out.values())

    @staticmethod
    def _evidence(graph: ResearchGraph, claims: list[str]) -> list[dict[str, Any]]:
        out = []
        for c in claims:
            source = graph.node(graph.source_of(c))
            out.append({"quote": graph.node(c)["quote"], "place": graph.node(c).get("place"), **{k: source.get(k) for k in ("title", "url", "year")}})
        return out

    def save(self, result: dict[str, Any]) -> None:
        self.s.runs_dir.mkdir(parents=True, exist_ok=True)
        path = self.s.runs_dir / f"{result['id']}.json"
        path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


def traceability(report: dict[str, Any]) -> tuple[int, int, int]:
    """(cited, supported, all) counts of drafted sentences.

    The traceability rate is cited / all: the share that cite a claim, and so a word-for-word source
    quote. Drafted sentences without a citation count against it, although the report leaves them out.
    """
    kept = report["summary"] + [s for sec in report["sections"] for s in sec["sentences"]]
    return len(kept), sum(s["supported"] for s in kept), len(kept) + len(report["removed"])


def table_notes(result: dict[str, Any]) -> list[str]:
    """Where each cited table row or figure caption is found, down to the row and column."""
    claims = {n["id"]: n for n in result.get("graph", {}).get("nodes", []) if n["kind"] == "claim"}
    source = {e["from"]: e["to"] for e in result.get("graph", {}).get("edges", []) if e["kind"] == "extracted_from"}
    number = {r["source"]: r["number"] for r in result["report"]["references"]}
    out = []
    for s in result["report"]["summary"] + [s for sec in result["report"]["sections"] for s in sec["sentences"]]:
        for c in s["claims"]:
            p = claims.get(c, {}).get("place")
            if not p:
                continue
            line = f"- [{number[source[c]]}] {p['label']}" + (f", \"{p['caption']}\"" if p["caption"] else "")
            if p["kind"] == "table":
                cells = s.get("cells", {}).get(c) or range(1, len(p["cells"]))
                line += f", row {p['row']} ({p['cells'][0]}): " + "; ".join(
                    f"{p['columns'][i] or 'value'} = {p['cells'][i]}" for i in cells if p["cells"][i])
            out.append(line + (" (caption only, the picture was not read)" if p["kind"] == "figure" else ""))
    return ["", "## Table and figure evidence", "", *dict.fromkeys(out)] if out else []


def to_markdown(result: dict[str, Any]) -> str:
    def line(s: dict) -> str:
        notes = [n for flag, n in ((not s["supported"], "weak support"), (s["contested"], "contested")) if flag]
        return s["text"] + " " + "".join(f"[{r}]" for r in s["refs"]) + (f" _({', '.join(notes)})_" if notes else "")

    report = result["report"]
    out = [f"# {result['query']}", "", " ".join(map(line, report["summary"]))]
    for section in report["sections"]:
        heading = re.sub(r"\s+", " ", section["heading"])
        out += ["", f"## {heading}", "", " ".join(map(line, section["sentences"]))]
    out += ["", "## References", ""]
    def entry(r: dict) -> str:
        by = r.get("by") or f"{r['authors']} ({r['year'] or 'n.d.'})"
        return f"{by}. {r['title']}. " + (f"_{r['venue']}_. " if r.get("venue") else "") + r["url"] \
            + (" (abstract only)" if r.get("abstract_only") else " (abstract, tables and figure captions only)" if r.get("opened") else "")

    out += [f"{r['number']}. {entry(r)}" for r in report["references"]]
    out += table_notes(result)
    if "further_reading" in report:
        if not any(r["paper"] for r in report["references"]):
            out += ["", "No journal or conference paper is cited in this report."]
        if report["further_reading"]:
            out += ["", "## More papers on this topic", "", "Found by the search, but not cited above.", ""]
            out += [f"- {entry(r)}" for r in report["further_reading"]]
    cited, supported, total = traceability(report)
    if total:
        conflicts = sum(e["kind"] == "contradicts" for e in result.get("graph", {}).get("edges", []))
        out += ["", "## Quality of this report", "",
                f"- Traceability rate: {cited / total:.0%} ({cited} of {total} sentences written cite a quoted source sentence)",
                f"- Checked support: {supported / total:.0%} ({supported} of {total} also passed the automatic meaning check)",
                f"- Contradictions flagged between sources: {conflicts}", "", f"_Written by {Settings().app_name}"
                + (f" with the language model {result['model']} ({result.get('service') or 'this computer'})" if result.get("model") else "") + "._"]
    return "\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Research a question and print a cited report.")
    parser.add_argument("question")
    parser.add_argument("--quick", action="store_true", help="one search and a short answer")
    parser.add_argument("--no-llm", action="store_true", help="rule-based mode, no language model")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    server = None if args.no_llm else start_server(Settings())
    try:
        orchestrator = Orchestrator(quick_settings(Settings()) if args.quick else Settings(), use_llm=not args.no_llm)
        result = orchestrator.run(
            args.question, lambda e: print(f"{e['t']:6.1f}s  {e['agent']}: {e['message']}", file=sys.stderr))
    finally:
        if server:
            server.terminate()
    orchestrator.save(result)
    print(to_markdown(result))


if __name__ == "__main__":
    main()
