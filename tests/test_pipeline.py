"""Fast tests with stand-in models, sources and API. No network, no cost."""
import json
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from research_platform.agents import CitationAgent, PlanningAgent, SynthesisAgent, VerificationAgent
from research_platform.config import Settings, quick_settings
from research_platform.graph import ResearchGraph
from research_platform.llm import LLMError, LocalLLM
from research_platform.nlp import split_sentences
from research_platform.orchestrator import Orchestrator, to_markdown, traceability
from research_platform.sources import PROVIDERS, _public, _read_pages, ieee, journals, page_text


class FakeNLP:
    """Everything is on topic. 'raises' and 'lowers' conflict; equal verbs agree."""

    def embed(self, texts):
        return np.ones((len(texts), 1), dtype=np.float32)

    def nli(self, pairs):
        def verb(t):
            return "raises" if "raises" in t else "lowers" if "lowers" in t else None

        rows = []
        for a, b in pairs:
            va, vb = verb(a), verb(b)
            rows.append([.05, .9, .05] if not va or not vb else [.9, .05, .05] if va == vb else [.05, .05, .9])
        return np.array(rows, dtype=np.float32).reshape(-1, 3)


def source(title, text, **extra):
    return {"provider": "test", "title": title, "url": f"https://example.org/{title}", "doi": None,
            "year": 2020, "authors": title, "text": text, **extra}


@pytest.fixture
def settings(tmp_path):
    return Settings(cache_dir=tmp_path / "c", runs_dir=tmp_path / "r")


def graph_with(*texts):
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    for i, t in enumerate(texts):
        g.add_claim(g.add_source(sq, source(f"s{i}", t)), sq, t, t, 0.9)
    return g


def test_sources_found_twice_are_merged():
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    a = g.add_source(sq, source("A Study", "x", doi="10.1/X"))
    assert g.add_source(sq, source("a study.", "x")) == a
    assert g.add_source(sq, source("other title", "x", doi="10.1/x")) == a
    assert len(g.nodes("source")) == 1


def test_claim_needs_a_verbatim_quote():
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    s = g.add_source(sq, source("a", "Coffee raises alertness."))
    with pytest.raises(ValueError):
        g.add_claim(s, sq, "claim", "Coffee cures everything.", 1)


def test_same_source_cannot_corroborate_itself():
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    s = g.add_source(sq, source("a", "one two"))
    a, b = g.add_claim(s, sq, "one", "one", 1), g.add_claim(s, sq, "two", "two", 1)
    with pytest.raises(ValueError):
        g.link_claims(a, b, "corroborates", 1, 1)


def test_verification_statuses_confidence_and_gaps(settings):
    g = graph_with("coffee raises it", "it raises", "tea lowers it", "nothing here")
    v = VerificationAgent(settings, FakeNLP())
    v.verify(g)
    assert [g.node(c)["status"] for c in ("C1", "C2", "C3", "C4")] == [
        "contested", "contested", "contested", "single-source"]
    assert g.node("C1")["confidence"] == pytest.approx(3 / 5)   # 2 for, 1 against
    assert g.node("C3")["confidence"] == pytest.approx(2 / 5)   # 1 for, 2 against
    assert g.clusters() == [["C1", "C2"]]
    assert "contradict" in v.gaps(g)["SQ1"]


def test_yes_or_no_questions_are_read_as_statements():
    from research_platform.agents import statement
    assert statement("Does tea help people sleep?") == "Tea help people sleep."
    assert statement("is the earth flat") == "The earth flat."
    for other in ("Why is the sky blue?", "Is tea or coffee better?", "How does tea work?", "Does it?"):
        assert statement(other) is None


def test_a_yes_and_a_no_conflict_however_they_are_worded(settings):
    class Sides(FakeNLP):
        def embed(self, texts):         # no two claims are similar enough to be compared with each other
            return np.eye(64, dtype=np.float32)[[len(t) for t in texts]]

        def nli(self, pairs):
            return np.array([[.9, .05, .05] if "yes" in a else [.05, .05, .9] if "no" in a else [.05, .9, .05] for a, _ in pairs], dtype=np.float32).reshape(-1, 3)
    def links(question, *texts):
        g = ResearchGraph(question)
        sq = g.add_subquestion(question, question)
        for i, t in enumerate(texts):
            g.add_claim(g.add_source(sq, source(f"s{i}", t)), sq, t, t, .9)
        v = VerificationAgent(settings, Sides())
        v.verify(g), v.verify(g)        # a second round must not add the same links again
        return {frozenset(e[:2]) for e in g.edges("contradicts")}, len(list(g.edges("contradicts")))
    assert links("Does tea help sleep?", "yes it helps", "no it does not", "tea is a plant") == ({frozenset({"C1", "C2"})}, 1)
    assert links("Does tea help sleep?", "yes it helps", "yes, a lot")[1] == 0
    assert links("Does tea help sleep?", "the belief that yes, it helps", "no it does not")[1] == 0
    assert links("Does tea help sleep?", "a group has claimed that yes, it helps", "no it does not")[1] == 0
    assert links("Does tea help sleep?", "yes it helps", "no: a negative association with sleep loss")[1] == 0
    assert links("How does tea work?", "yes it helps", "no it does not")[1] == 0


def test_same_authors_are_not_independent(settings):
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    for t in ("a", "b"):
        g.add_claim(g.add_source(sq, source(t, f"{t} raises", authors="Same Team")), sq, f"{t} raises", f"{t} raises", 1)
    VerificationAgent(settings, FakeNLP()).verify(g)
    assert g.node("C1")["status"] == "single-source"


def test_shared_authors_are_not_independent():
    def check(a, b):
        g = ResearchGraph("q")
        sq = g.add_subquestion("q", "q")
        for t, authors in (("one", a), ("two", b)):
            g.add_claim(g.add_source(sq, source(t, t, authors=authors)), sq, t, t, 1)
        return VerificationAgent.independent(g, "C1", "C2")
    assert not check("B Smith, Deborah L. Wingard, Tyler Smith et al.", "Smith B, Wingard DL, Smith TC et al.")
    assert check("Rob M. van Dam, Frank B. Hu", "Smith B, Wingard DL")
    assert not check("Lee", "Lee")
    assert check("", "")


def test_a_wikipedia_article_does_not_confirm_a_page_it_cites():
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    article = source("article", "one", authors="Wikipedia contributors")
    for s in (article, source("page", "two", authors="site.org", via=article["url"])):
        g.add_claim(g.add_source(sq, s), sq, s["text"], s["text"], 1)
    assert not VerificationAgent.independent(g, "C1", "C2")


def test_citation_agent_drops_uncited_and_flags_unsupported(settings):
    g = graph_with("coffee raises it")
    VerificationAgent(settings, FakeNLP()).verify(g)
    draft = {"summary": [{"text": "C1 [academic, single-source, confidence 0.67] It raises.", "claims": ["C1", "C1"]}, {"text": "Made up.", "claims": ["C9"]}],
             "sections": [{"heading": "h", "sentences": [{"text": "It lowers.", "claims": ["C1"]}]}]}
    r = CitationAgent(settings, FakeNLP()).check(g, draft)
    assert [s["text"] for s in r["summary"]] == ["It raises."] and r["summary"][0]["supported"]
    assert r["removed"][0]["text"] == "Made up."
    assert not r["sections"][0]["sentences"][0]["supported"]
    assert traceability(r) == (2, 1, 3)      # one of three drafted sentences had no valid citation
    assert r["references"][0]["number"] == 1 and r["summary"][0]["refs"] == [1]


def test_journal_papers_are_referenced_in_full(settings, monkeypatch):
    work = {"id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/x", "title": "Coffee raises it", "type": "article",
            "publication_year": 2019, "authorships": [{"author": {"display_name": n}} for n in ("A One", "B Two")],
            "primary_location": {"source": {"display_name": "Journal of Tests", "type": "journal"}},
            "biblio": {"volume": "4", "issue": "2", "first_page": "10", "last_page": "19"},
            "abstract_inverted_index": {"coffee": [0], "raises": [1], "it": [2]}}
    monkeypatch.setattr("research_platform.sources._get", lambda *a, **k: json.dumps({"results": [work]}))
    paper = journals("coffee", 4, settings.cache_dir)[0]
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    g.add_claim(g.add_source(sq, paper), sq, "coffee raises it", "coffee raises it", 1)
    g.add_source(sq, {**paper, "title": "Another paper", "url": "https://doi.org/10.1/y", "doi": "10.1/y"})
    VerificationAgent(settings, FakeNLP()).verify(g)
    r = CitationAgent(settings, FakeNLP()).check(
        g, {"summary": [{"text": "It raises.", "claims": ["C1"]}], "sections": []})
    text = to_markdown({"query": "q", "report": r})
    assert "1. A One, B Two (2019). Coffee raises it. _Journal of Tests, 4(2), 10-19_. https://doi.org/10.1/x (abstract only)" in text
    assert [p["title"] for p in r["further_reading"]] == ["Another paper"]
    assert "No journal or conference paper" not in text
    work.update(doi="https://doi.org/10.1109/z", type="conference-paper")
    work["primary_location"] = {"source": {"display_name": "Conf", "type": "conference"}, "raw_source_name": "2024 Conf A &amp; B"}
    talk = ieee("coffee", 4, settings.cache_dir)[0]
    assert (talk["paper"], talk["venue"], talk["publisher"]) == ("conference", "2024 Conf A & B", "IEEE")


def test_pipeline_searches_again_on_a_gap_and_survives_a_failed_provider(settings):
    seen = []

    def good(query, n, cache):
        seen.append(query)
        i = len(seen)
        return [source(f"p{i}", f"Drinking coffee every day raises alertness in study number {i}. " * 2)]

    def broken(query, n, cache):
        raise ValueError("down")

    o = Orchestrator(settings, FakeNLP(), use_llm=False, providers={"good": good, "broken": broken})
    result = o.run("Does coffee raise alertness?")
    assert len(seen) == 2 and len(result["rounds"]) == 2
    assert result["rounds"][0]["gaps"] and result["mode"] == "rule-based"
    assert any("broken" in e["message"] for e in result["events"])
    o.save(result)
    assert json.loads(next(settings.runs_dir.glob("*.json")).read_text(encoding="utf-8"))["id"] == result["id"]
    assert "## References" in to_markdown(result)


def test_sources_follow_the_subject(settings, monkeypatch):
    used = []
    class Planner:
        calls = []
        def available(self): return True
        def ask(self, purpose, *a, **k):
            return {"current_events": True,
                    "subquestions": [{"question": "q", "search_query": "chess"}]}
    fake = {name: (lambda q, n, c, name=name: used.append(name) or []) for name in PROVIDERS}
    settings.max_rounds = 1
    monkeypatch.setattr("research_platform.agents.PlanningAgent.subject", lambda self, q: ["culture_everyday", "science_technology"])
    Orchestrator(settings, FakeNLP(), Planner(), fake).run("Who invented chess?")
    assert sorted(set(used)) == ["acm", "ieee", "journals", "news", "web", "wikipedia"]


def test_crossref_takes_over_when_openalex_refuses(monkeypatch, tmp_path):
    from research_platform import sources
    item = {"DOI": "10.1109/x.1", "title": ["Finding faults"], "type": "proceedings-article", "author": [{"given": "A", "family": "B"}],
            "container-title": ["Conf"], "issued": {"date-parts": [[2024]]}}
    def get(url, params, cache, headers=None, attempts=3):
        if "openalex" in url:
            raise sources.SourceError("HTTP 429")
        assert params["filter"] == "prefix:10.1109"
        return json.dumps({"message": {"items": [item]}})
    monkeypatch.setattr(sources, "_get", get)
    [r] = sources.ieee("faults", 5, tmp_path)
    assert (r["paper"], r["publisher"], r["year"], r["text"]) == ("conference", "IEEE", 2024, "")


def test_quick_answers_are_split_into_cited_sentences():
    parse = lambda t: [(s["text"], s["claims"]) for s in SynthesisAgent.parse(t, ["C4", "C7"])]
    assert parse("It rises [1][2]. It also falls. [2]") == [("It rises.", ["C4", "C7"]), ("It also falls.", ["C7"])]
    assert parse("No source here. It rises [1, 9].") == [("No source here.", []), ("It rises.", ["C4"])]
    assert parse("It rises [1]. Made up.") == [("It rises.", ["C4"]), ("Made up.", [])]
    assert parse("It rises (4), as stated in fact 4. [1]") == [("It rises.", ["C4"])]
    assert parse("It rises, as per facts 1 and 3. [1]\nIt falls, per fact 1. [2]") == [("It rises.", ["C4"]), ("It falls.", ["C7"])]
    assert parse("It rises [1]. Cut off in the mid") == [("It rises.", ["C4"])]
    assert parse("It rises. [1]\nIt falls. [2]\nIt rises. [1]") == [("It rises.", ["C4"]), ("It falls.", ["C7"])]


def test_quick_mode_searches_once_and_skips_a_slow_provider(settings):
    class Model:
        calls = []
        def available(self): return True
        def stream(self, purpose, system, user, on_text, grammar):
            on_text("Coffee raises")
            return "Coffee raises alertness [1]."
    def slow(q, n, c):
        time.sleep(1)
        return [source("slow", "Coffee raises alertness according to this very slow source of text. " * 2)]
    def fast(q, n, c):
        return [source("fast", "Coffee raises alertness according to this other source of text. " * 2)]
    s = quick_settings(settings)
    s.search_deadline = .3
    seen = []
    r = Orchestrator(s, FakeNLP(), Model(), {"slow": slow, "fast": fast}).run("Does coffee raise alertness?", on_partial=seen.append)
    assert [n["title"] for n in r["graph"]["nodes"] if n["kind"] == "source"] == ["fast"]
    assert r["speed"] == "quick" and len(r["rounds"]) == 1 and r["report"]["summary"][0]["refs"] == [1]
    assert seen[0]["evidence"][0]["title"] == "fast" and seen[1] == {"text": "Coffee raises"}


def test_web_pages_keep_paragraphs_and_private_addresses_are_refused():
    page = "<nav><p>" + "menu " * 30 + "</p></nav><p>Chess <b>began</b> in India, and later spread to Persia and then to Europe.</p>"
    assert page_text(page) == "Chess began in India, and later spread to Persia and then to Europe."
    assert not any(map(_public, ("http://127.0.0.1/x", "http://localhost/", "http://192.168.1.1/", "file:///c:/x")))


def test_publisher_pages_are_never_opened(settings, monkeypatch):
    opened = []
    monkeypatch.setattr("research_platform.sources._page", lambda url, cache: opened.append(url) or ("x" * 400, []))
    hits = [(u, "t", None) for u in ("https://doi.org/10.1145/1", "https://ieeexplore.ieee.org/document/1",
                                     "https://dl.acm.org/doi/1", "https://www.example.org/a")]
    assert [r["url"] for r in _read_pages("web", hits, 4, settings.cache_dir)] == ["https://www.example.org/a"] == opened


def test_no_evidence_gives_an_empty_report(settings):
    o = Orchestrator(settings, FakeNLP(), use_llm=False, providers={"none": lambda q, n, c: []})
    assert o.run("Does coffee raise alertness?")["report"]["sections"] == []


def reply(content, finish="stop", ok=True):
    return NS(ok=ok, status_code=200 if ok else 500, text="boom", json=lambda: {
        "choices": [{"finish_reason": finish, "message": {"content": content}}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7}})


def test_llm_answers_and_errors(settings, monkeypatch):
    llm = LocalLLM(settings)
    answers = [reply('{"a": 1}'), reply("{", "stop"), reply("x", "length"), reply("", ok=False)]
    monkeypatch.setattr(LocalLLM, "_send", lambda self, body: (lambda r: (200 if r.ok else 500, json.dumps(r.json()) if r.ok else r.text))(answers.pop(0)))
    assert llm.ask("t", "s", "u", {"type": "object"}) == {"a": 1}
    assert llm.calls[0]["output_tokens"] == 7
    for _ in range(3):
        with pytest.raises(LLMError):
            llm.ask("t", "s", "u", {"type": "object"})


def test_sentences_occur_verbatim_and_abbreviations_hold():
    text = "Smith et al. found a rise, e.g. in adults. It was 3.5 points.\nNew line here."
    parts = split_sentences(text)
    assert parts == ["Smith et al. found a rise, e.g. in adults.", "It was 3.5 points.", "New line here."]
    assert all(p in text for p in parts)
    assert split_sentences("RESULTS: It rose. Conclusions It fell. Results were mixed.") == [
        "It rose.", "It fell.", "Results were mixed."]


def test_page_has_no_garbled_characters():
    import re
    from pathlib import Path
    from research_platform import server
    text = Path(server.__file__).with_name("static").joinpath("index.html").read_text(encoding="utf-8")
    # UTF-8 text that was read as Windows-1252 shows up as one of these letters followed by a symbol.
    assert not re.search("[\u00c2\u00c3\u00e2][\u0080-\u00bf\u2010-\u2122\u0152-\u0192]", text)


def test_old_web_pages_keep_their_accents_and_quotes():
    from research_platform.sources import page_text
    line = "The caf\u00e9 owner said \u201clead was everywhere\u201d in the city, and many other writers agreed with this."
    page = f'<html><head><meta charset="windows-1252"></head><body><p>{line}</p></body></html>'
    assert page_text(page.encode("cp1252")) == line
    assert page_text(page.replace("windows-1252", "utf-8").encode("utf-8")) == line


def test_a_wrong_citation_is_replaced_by_the_claim_that_supports_the_sentence(settings):
    g = graph_with("coffee raises it", "coffee lowers it")
    VerificationAgent(settings, FakeNLP()).verify(g)
    draft = {"summary": [{"text": "It lowers.", "claims": ["C1"]}], "sections": []}
    [s] = CitationAgent(settings, FakeNLP()).check(g, draft)["summary"]
    assert (s["claims"], s["first_cited"], s["supported"]) == (["C2"], ["C1"], True)
    [s] = CitationAgent(settings, FakeNLP()).check(g, draft, correct=False)["summary"]
    assert s["claims"] == ["C1"] and not s["supported"]


def test_unsupported_sentences_are_reworded_or_left_out(settings):
    g = graph_with("coffee raises it", "coffee lowers sleep")
    VerificationAgent(settings, FakeNLP()).verify(g)
    draft = {"summary": [{"text": "Coffee raises it.", "claims": ["C1"]}, {"text": "It cures all.", "claims": ["C1"]},
                         {"text": "It is magic.", "claims": ["C2"]}], "sections": []}
    seen = []
    def rewrite(question, weak):
        seen.extend(weak)
        return ["Coffee raises it a lot [1].", "Coffee is still magic."]
    r = CitationAgent(settings, FakeNLP()).check(g, draft, rewrite=rewrite)
    assert seen == [("It cures all.", "coffee raises it"), ("It is magic.", "coffee lowers sleep")]
    assert [s["text"] for s in r["summary"]] == ["Coffee raises it.", "Coffee raises it a lot."] and all(s["supported"] for s in r["summary"])
    assert r["summary"][1]["first_text"] == "It cures all." and [s["text"] for s in r["dropped"]] == ["It is magic."]
    assert len(r["references"]) == 1 and [s["supported"] for s in r["drafted"]] == [True, False, False]
    # When nothing passes, the answer quotes a source.
    r = CitationAgent(settings, FakeNLP()).check(g, {"summary": draft["summary"][2:], "sections": []}, rewrite=lambda q, w: [""])
    assert r["summary"][0]["text"] == "coffee lowers sleep" and r["summary"][0]["quoted"] and len(r["references"]) == 1


def test_parts_can_be_switched_off(settings):
    from dataclasses import replace
    g = graph_with("coffee raises it", "coffee lowers it")
    VerificationAgent(replace(settings, without=("contradictions",)), FakeNLP()).verify(g)
    assert not list(g.edges("contradicts")) and g.node("C1")["status"] == "single-source"
    s = replace(quick_settings(settings), without=("planning",))
    g = ResearchGraph("Does tea help sleep?")
    PlanningAgent(s, None, None).plan(g)       # no subject is chosen, so no model is needed
    assert "wikipedia" in g.node("Q")["providers"] and g.node("Q")["subject"] is None


TABLE = """<h2>Deaths</h2><table class="wikitable"><caption>Table 4. Deaths by energy source</caption>
<tr><th rowspan="2">Source</th><th colspan="2">Deaths per TWh</th></tr><tr><th>Air pollution</th><th>Accidents</th></tr>
<tr><td>Coal</td><td>24.5</td><td>0.12</td></tr><tr><td>Nuclear</td><td colspan="2">0.03<sup>a</sup></td></tr></table>
<table><tr><td>menu</td><td>links</td></tr></table>
<figure><img><figcaption>Figure 2: Deaths fell by 40% between 1990 and 2010 in all the regions studied.</figcaption></figure>"""


def test_table_rows_keep_their_columns_and_place():
    from research_platform import tables
    coal, nuclear, figure = tables.read(TABLE)
    assert (coal["label"], coal["caption"], coal["row"]) == ("Table 4", "Deaths by energy source", 1)
    assert coal["columns"] == ["Source", "Deaths per TWh / Air pollution", "Deaths per TWh / Accidents"]
    assert coal["cells"] == ["Coal", "24.5", "0.12"] and nuclear["cells"] == ["Nuclear", "0.03", "0.03"]
    assert "Air pollution: 24.5" in coal["text"]
    assert (figure["kind"], figure["label"]) == ("figure", "Figure 2")
    assert tables.cells_used(coal, "Coal causes 24.5 deaths per TWh.") == [1]
    assert tables.numbers_match("It is 24.5.", [coal["text"]]) and not tables.numbers_match("It is 25.", [coal["text"]])


def test_a_table_row_is_cited_with_its_cells_and_a_wrong_number_is_weak(settings):
    from research_platform import tables
    g = ResearchGraph("q")
    sq = g.add_subquestion("q", "q")
    rows = tables.read(TABLE)
    s = g.add_source(sq, source("page", "Some text.", tables=rows))
    c = g.add_claim(s, sq, rows[0]["text"], rows[0]["text"], 1, rows[0])
    with pytest.raises(ValueError):
        g.add_claim(s, sq, "x", "x", 1, {**rows[0], "cells": ["Coal", "99", "1"]})
    VerificationAgent(settings, FakeNLP()).verify(g)
    class Agrees(FakeNLP):
        def nli(self, pairs): return np.array([[.9, .05, .05]] * len(pairs), dtype=np.float32)
    draft = {"summary": [{"text": "Coal causes 24.5 deaths.", "claims": [c]}, {"text": "Coal causes 99 deaths.", "claims": [c]}], "sections": []}
    right, wrong = CitationAgent(settings, Agrees()).check(g, draft)["summary"]
    assert right["supported"] and right["cells"] == {c: [1]} and not wrong["supported"]


def test_page_questions_come_first_and_can_be_cancelled(settings, monkeypatch):
    import time
    from research_platform import server
    ran, hold = [], {"on": True}
    class Runs:
        def __init__(self, *a): pass
        def run(self, question, on_event, run_id, on_partial):
            ran.append(question)
            while hold["on"] and question != "a page question":
                on_event({"message": "step"})
                time.sleep(.01)
            return {}
        def save(self, result): pass
    monkeypatch.setattr(server, "Orchestrator", Runs)
    monkeypatch.setattr(server, "_ensure_model", lambda: None)
    monkeypatch.setattr(server, "jobs", {})
    def until(job, state):
        for _ in range(500):
            if server.job(job)["state"] == state:
                return True
            time.sleep(.01)
    ask = lambda q, b=False: server.start(server.Ask(question=q, background=b))["id"]
    test = ask("a background test", True)
    assert until(test, "running")
    page = ask("a page question")
    assert until(page, "done") and server.job(test)["state"] == "queued"      # the test gave way in the middle
    slow = ask("a slow question")
    assert until(slow, "running")
    second = ask("another slow question")
    assert server.job(second)["ahead"]["question"] == "a slow question"
    server.cancel(second)
    assert server.job(second)["state"] == "cancelled"
    server.cancel(slow)
    assert until(slow, "cancelled")
    hold["on"] = False
    assert until(test, "done") and "another slow question" not in ran


def test_remarks_about_the_facts_and_unfinished_endings_are_left_out():
    parse = SynthesisAgent.parse
    assert [s["text"] for s in parse("It is a trait of ACHOO syndrome, which is. [1]\nThe given facts do not cover cats. [1]", ["C1"])] \
        == ["It is a trait of ACHOO syndrome."]
    assert len(parse("The facts focus on dogs. [1]\nThe provided facts say nothing on cats. [1]", ["C1"])) == 1


def test_found_tables_are_listed_with_the_rows_that_became_claims(settings):
    from research_platform import tables
    g = ResearchGraph("coal deaths")
    sq = g.add_subquestion("coal deaths", "coal deaths")
    coal, nuclear, _ = tables.read(TABLE)
    s = g.add_source(sq, source("page", "Some text.", tables=[coal, nuclear]))
    c = g.add_claim(s, sq, coal["text"], coal["text"], 1, coal)
    g.node("Q")["_tables"] = [(s, coal, .9), (s, nuclear, .5), (s, coal, .9)]
    [found] = Orchestrator._tables(g)
    assert found["label"] == "Table 4" and [r["claim"] for r in found["rows"]] == [c, None]


def test_a_repeated_question_opens_its_saved_report(settings, monkeypatch, tmp_path):
    from research_platform import server
    from research_platform.orchestrator import VERSION
    monkeypatch.setattr(server.settings, "runs_dir", tmp_path)
    run = {"id": "abcdefabcdef", "query": "Do cats sleep?", "version": VERSION, "mode": "llm", "speed": "quick", "report": {"summary": [1]}}
    (tmp_path / "abcdefabcdef.json").write_text(json.dumps(run), encoding="utf-8")
    assert server._saved("do cats sleep", False) == "abcdefabcdef"
    assert server._saved("do cats sleep", True) is None and server._saved("do dogs sleep", False) is None


def test_free_models_are_tried_in_turn_and_keys_stay_private(settings, monkeypatch, tmp_path):
    from research_platform import online
    from research_platform.llm import LocalLLM, obj, STR
    secret = "gsk_" + "a1" * 20
    monkeypatch.setattr(online, "KEYS", tmp_path)
    monkeypatch.setattr(online, "_resting", {})
    llm, notes, sent = online.FreeLLM(settings), [], []
    llm.on_note = notes.append
    assert llm._services() == []        # no key, so nothing is sent anywhere
    (tmp_path / "groq.txt").write_text(secret + "\n", encoding="utf-8")
    (tmp_path / "gemini.txt").write_text("AIza" + "b2" * 18, encoding="utf-8")
    assert [s["ready"] for s in online.status()] == [True, True, False] and secret not in str(online.status())

    class Reply:
        encoding = None
        def __init__(self, code=200, text="", headers={}): self.status_code, self.ok, self.text, self.headers = code, code == 200, text, headers
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def iter_lines(self): return [b"data: " + json.dumps({"choices": [{"delta": {"content": self.text}}]}).encode(), b"data: [DONE]"]
    def post(url, json, headers, **k):
        sent.append((url.split("/")[2], json["model"], headers["Authorization"]))
        if "groq" in url:
            return Reply(429 if "120b" in json["model"] else 401, f"bad key {secret}")
        return Reply(text="**Yes, it does.** \u30101\u3011" if "response_format" not in json else 'Here: {"answer": "yes"}')
    monkeypatch.setattr(online.requests, "post", post)
    assert llm.stream("answer", "s", "u", grammar="x") == "Yes, it does. [1]"
    assert [m for _, m, _ in sent] == ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "gemini-3.8-flash"]      # the third Groq model is skipped with a refused key
    assert all((secret in auth) == ("groq" in host) for host, _, auth in sent)
    assert secret not in str(notes) + str(llm.calls) and llm.calls[-1]["service"] == "Google Gemini"
    assert llm.ask("x", "s", "u", obj(answer=STR)) == {"answer": "yes"} and len(sent) == 4     # Groq rests meanwhile
    monkeypatch.setattr(LocalLLM, "ask", lambda self, purpose, system, user, schema=None, max_tokens=0: ("local", user))
    assert llm.ask("x", "s", "u", obj(other=STR)) == ("local", "u")     # no online answer has the right form


def test_a_long_local_answer_can_be_interrupted(settings):
    import threading, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from research_platform.llm import LLMError, LocalLLM
    slow = threading.Event()

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if slow.is_set():
                time.sleep(3)
            reply = json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "fine"}}], "usage": {"prompt_tokens": 3}}).encode()
            try:
                self.send_response(200); self.send_header("Content-Length", str(len(reply))); self.end_headers(); self.wfile.write(reply)
            except OSError:
                pass
        def log_message(self, *a): pass
    server = HTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    settings.llm_url = f"http://127.0.0.1:{server.server_port}"
    llm = LocalLLM(settings)
    assert llm.ask("x", "s", "u") == "fine" and llm.calls[0]["input_tokens"] == 3
    class Wanted(Exception): pass
    def interrupt(): raise Wanted
    slow.set()
    llm.interrupt, start = interrupt, time.time()
    with pytest.raises(Wanted):
        llm.ask("x", "s", "u")
    assert time.time() - start < 2 and not LocalLLM._lock.locked()
    server.shutdown(); server.server_close()
    llm.interrupt = None
    with pytest.raises(LLMError):
        llm.ask("x", "s", "u")


def test_automatic_picks_a_model_by_the_question(settings, monkeypatch, tmp_path):
    from research_platform import online
    for question, kind in {
            "Is it safe to take my diabetes tablets with coffee?": "private", "I am pregnant, can I eat papaya?": "private",
            "How can I learn Python?": "private", "Can we get our loan cancelled?": "private", "How do we measure our universe?": "evidence",
            "Who owns the number +91 98765 43210?": "private", "Can someone@example.com be traced?": "private",
            "Is type I diabetes inherited?": "evidence", "Did World War I cause the 1918 flu to spread?": "evidence", "Do US tax cuts raise growth?": "evidence",
            "How does recursion work in Python?": "technical", "Who invented the telephone?": "lookup", "What is the population of India?": "lookup",
            "What is the population of India compared with China?": "evidence", "What are the effects of caffeine?": "evidence",
            "Does coffee reduce the risk of type 2 diabetes?": "evidence", "do ai can cause wars": "evidence"}.items():
        assert online.route(question) == kind, question
    assert online.route("Who invented the telephone?", deep=True) == "evidence"
    monkeypatch.setattr(online, "KEYS", tmp_path)
    monkeypatch.setattr(online, "_resting", {})
    monkeypatch.setattr(online, "_closed", {})
    (tmp_path / "groq.txt").write_text("gsk_" + "a1" * 20, encoding="utf-8")
    sent, notes = [], []
    def post(url, secret, body, on_text):
        sent.append(body["model"])
        if len(sent) == 1:
            raise ValueError
        return "Yes. [1]", 0.0
    monkeypatch.setattr(online.FreeLLM, "_post", staticmethod(post))
    llm = online.FreeLLM(settings, "auto", "Who invented the telephone?")
    llm.on_note = notes.append
    assert llm.stream("answer", "s", "u") == "Yes. [1]"
    assert sent == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]        # the usual order follows when the first pick fails
    assert notes[0].startswith("Automatic model choice") and llm.picked()["first"] == "openai/gpt-oss-20b"
    private = online.FreeLLM(settings, "auto", "Is my salary taxed?")
    assert private._online("x", "s", "u", {}, str) == (False, None) and len(sent) == 2       # nothing left this computer
    assert online.FreeLLM(settings, "groq", "Is my salary taxed?").picked() is None         # the reader's own choice is followed


def test_online_answers_with_odd_citations_and_closed_accounts(settings, monkeypatch, tmp_path):
    from research_platform import online
    from research_platform.agents import SynthesisAgent
    text = online.tidy("No fact addresses whether plants can hear sounds. [1\u20113]")
    assert text.endswith("[1, 2, 3]") and online.tidy("Up by 3-5 [2, 4\u20135].") == "Up by 3-5 [2, 4, 5]."
    assert SynthesisAgent.parse(text, ["C1", "C2", "C3"])[0]["claims"] == ["C1", "C2", "C3"]     # the reader is told
    monkeypatch.setattr(online, "KEYS", tmp_path)
    monkeypatch.setattr(online, "_resting", {})
    monkeypatch.setattr(online, "_closed", {})
    (tmp_path / "gemini.txt").write_text("AQ." + "b2" * 25, encoding="utf-8")

    class Reply:
        status_code, ok, headers = 403, False, {}
        text = "The Gemini API free tier is not available for this project."
        def __enter__(self): return self
        def __exit__(self, *a): pass
    monkeypatch.setattr(online.requests, "post", lambda *a, **k: Reply())
    llm = online.FreeLLM(settings)
    assert llm._online("x", "s", "u", {}, str) == (False, None) and llm._services() == []
    gemini = [s for s in online.status() if s["id"] == "gemini"][0]
    assert not gemini["ready"] and "free tier" in gemini["problem"]


def test_follow_up_covers_every_gap(settings):
    graph = ResearchGraph("q")
    a, b = graph.add_subquestion("Does coffee help sleep?", "coffee sleep"), graph.add_subquestion("Is tea a stimulant?", "tea")

    class Model:
        def ask(self, *a, **k): return {"queries": [{"number": 1, "search_query": "caffeine insomnia trial"}]}
    planner = PlanningAgent.__new__(PlanningAgent)
    planner.s, planner.llm = settings, Model()
    new = planner.follow_up(graph, {a: "no agreement", b: "no agreement"})
    assert new[a] == "caffeine insomnia trial" and new[b]


def test_evaluation_repeats_answers_made_without_openalex(settings, monkeypatch, tmp_path):
    from evaluation import end_to_end as e
    from research_platform import sources
    calls, waits = [], []
    monkeypatch.setattr(e, "OUT", tmp_path)
    monkeypatch.setattr(e, "sample", lambda n: [{"dataset": "general", "id": "a", "question": "Q?", "gold": "yes"}])
    monkeypatch.setattr(e, "openalex_ready", lambda: True)
    monkeypatch.setattr(e.time, "sleep", waits.append)
    row = {"answer": "yes", "sentences": 1, "cited": 1, "supported": 1, "sources_found": 1, "sources_cited": 1}
    def closed(q, llm):
        calls.append("closed")
        if len(calls) == 1:
            raise LLMError("the model stopped")
        return dict(row)
    def single(*a):
        calls.append("single")
        sources.refused += calls.count("single") == 1       # the connection was lost during the first try
        return dict(row)
    monkeypatch.setattr(e, "closed_book", closed)
    monkeypatch.setattr(e, "single_pass", single)
    monkeypatch.setattr(e, "platform", lambda *a: dict(row))
    e.run(1, settings, None)
    saved = [json.loads(x) for x in (tmp_path / "end_to_end.jsonl").read_text(encoding="utf-8").splitlines()]
    assert calls == ["closed", "closed", "single", "single"] and len(waits) == 2
    assert [r["system"] for r in saved] == e.SYSTEMS and not any("error" in r for r in saved)
    e.run(1, settings, None)        # everything is done, so nothing is asked again
    assert len(calls) == 4


def test_labels_are_saved_and_the_verdict_stays_hidden(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from research_platform import server
    monkeypatch.setattr(server, "LABELS", tmp_path)
    (tmp_path / "label_pairs.json").write_text(json.dumps([{"id": "P1", "question": "Q?", "a": "one", "b": "two"}]), encoding="utf-8")
    page = TestClient(server.app)
    assert page.post("/api/labels", json={"id": "P1", "label": "conflict"}).json() == {"done": 1}
    assert page.post("/api/labels", json={"id": "P1", "label": "agree"}).json() == {"done": 1}      # changing an answer
    assert page.post("/api/labels", json={"id": "P9", "label": "agree"}).status_code == 404
    assert page.post("/api/labels", json={"id": "P1", "label": "maybe"}).status_code == 422
    assert page.get("/api/labels").json() == {"pairs": [{"id": "P1", "question": "Q?", "a": "one", "b": "two"}], "labels": {"P1": "agree"}}
    assert "Statement A" in page.get("/label").text
