"""The shared research graph. Every agent reads from it and writes to it.

Node kinds: query, subquestion, source, claim.
Edge kinds:
  query -decomposes-> subquestion
  source -retrieved_for-> subquestion
  claim -extracted_from-> source
  claim -answers-> subquestion
  claim -corroborates-> claim   (stored once per pair)
  claim -contradicts-> claim    (stored once per pair)
"""
from __future__ import annotations

import re
import threading
from typing import Any, Iterator

import networkx as nx


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


class ResearchGraph:
    def __init__(self, query: str):
        self._g = nx.MultiDiGraph()
        self._lock = threading.RLock()
        self._counters = {"subquestion": 0, "source": 0, "claim": 0}
        self._source_keys: dict[str, str] = {}
        self.query = query
        self._g.add_node("Q", kind="query", text=query)

    # -- writing ---------------------------------------------------------
    def _new_id(self, kind: str) -> str:
        self._counters[kind] += 1
        return {"subquestion": "SQ", "source": "S", "claim": "C"}[kind] + str(self._counters[kind])

    def add_subquestion(self, text: str, search_query: str) -> str:
        with self._lock:
            node = self._new_id("subquestion")
            self._g.add_node(node, kind="subquestion", text=text, search_query=search_query)
            self._g.add_edge("Q", node, kind="decomposes")
            return node

    def add_source(self, subquestion: str, source: dict[str, Any], round_no: int = 1) -> str:
        """Add a source, merging records of the same work found through different providers."""
        keys = [f"title:{_normalise(source['title'])}", f"url:{source['url']}"]
        if source.get("doi"):
            keys.append(f"doi:{source['doi'].lower()}")
        with self._lock:
            node = next((self._source_keys[k] for k in keys if k in self._source_keys), None)
            if node is None:
                node = self._new_id("source")
                self._g.add_node(node, kind="source", round=round_no, **source)
            for key in keys:
                self._source_keys.setdefault(key, node)
            if not self.has_edge(node, subquestion, "retrieved_for"):
                self._g.add_edge(node, subquestion, kind="retrieved_for", round=round_no)
            return node

    def add_claim(self, source: str, subquestion: str, text: str, quote: str, relevance: float,
                  place: dict[str, Any] | None = None) -> str:
        """Add a claim with the source sentence it rests on, which must occur verbatim, or with the
        table row or figure caption it rests on, which must be one read from that source."""
        with self._lock:
            if place not in self._g.nodes[source].get("tables", []) if place else quote not in self._g.nodes[source]["text"]:
                raise ValueError("claim quote does not occur in its source")
            for claim in self.claims_of_source(source):
                if self._g.nodes[claim]["text"] == text:
                    if not self.has_edge(claim, subquestion, "answers"):
                        self._g.add_edge(claim, subquestion, kind="answers", relevance=relevance)
                    return claim
            node = self._new_id("claim")
            self._g.add_node(node, kind="claim", text=text, quote=quote, status="unverified", confidence=0.0,
                             **({"place": place} if place else {}))
            self._g.add_edge(node, source, kind="extracted_from")
            self._g.add_edge(node, subquestion, kind="answers", relevance=relevance)
            return node

    def link_claims(self, a: str, b: str, kind: str, similarity: float, probability: float) -> None:
        if kind not in ("corroborates", "contradicts"):
            raise ValueError(kind)
        with self._lock:
            if self.source_of(a) == self.source_of(b):
                raise ValueError("claims from one source are not independent evidence")
            if not (self.has_edge(a, b, kind) or self.has_edge(b, a, kind)):
                self._g.add_edge(a, b, kind=kind, similarity=similarity, probability=probability)

    def unlink(self, kind: str) -> None:
        with self._lock:
            self._g.remove_edges_from([(a, b, k) for a, b, k, d in self._g.edges(keys=True, data=True) if d["kind"] == kind])

    def update(self, node: str, **values: Any) -> None:
        with self._lock:
            self._g.nodes[node].update(values)

    # -- reading ---------------------------------------------------------
    def node(self, node: str) -> dict[str, Any]:
        return self._g.nodes[node]

    def __contains__(self, node: str) -> bool:
        return node in self._g

    def nodes(self, kind: str) -> list[str]:
        with self._lock:
            return [n for n, d in self._g.nodes(data=True) if d["kind"] == kind]

    def has_edge(self, a: str, b: str, kind: str) -> bool:
        with self._lock:
            return any(d["kind"] == kind for d in self._g.get_edge_data(a, b, default={}).values())

    def edges(self, kind: str) -> Iterator[tuple[str, str, dict[str, Any]]]:
        with self._lock:
            found = [(a, b, d) for a, b, d in self._g.edges(data=True) if d["kind"] == kind]
        return iter(found)

    def source_of(self, claim: str) -> str:
        return next(b for _, b, d in self._g.out_edges(claim, data=True) if d["kind"] == "extracted_from")

    def claims_of_source(self, source: str) -> list[str]:
        return [a for a, _, d in self._g.in_edges(source, data=True) if d["kind"] == "extracted_from"]

    def claims_for(self, subquestion: str) -> list[str]:
        """Claims for a sub-question, most relevant first."""
        with self._lock:
            found = [(d["relevance"], a) for a, _, d in self._g.in_edges(subquestion, data=True)
                     if d["kind"] == "answers"]
        return [claim for _, claim in sorted(found, key=lambda x: -x[0])]

    def sources_for(self, subquestion: str) -> list[str]:
        with self._lock:
            return [a for a, _, d in self._g.in_edges(subquestion, data=True)
                    if d["kind"] == "retrieved_for"]

    def linked_claims(self, claim: str, kind: str) -> list[str]:
        with self._lock:
            out = [b for _, b, d in self._g.out_edges(claim, data=True) if d["kind"] == kind]
            return out + [a for a, _, d in self._g.in_edges(claim, data=True) if d["kind"] == kind]

    def clusters(self) -> list[list[str]]:
        """Groups of corroborating claims, largest first. Lone claims are left out."""
        links = nx.Graph()
        links.add_edges_from((a, b) for a, b, _ in self.edges("corroborates"))
        groups = [sorted(c, key=lambda n: int(n[1:])) for c in nx.connected_components(links)]
        return sorted(groups, key=lambda c: (-len(c), c))

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "query": self.query,
                "nodes": [{"id": n, **d} for n, d in self._g.nodes(data=True)],
                "edges": [{"from": a, "to": b, **d} for a, b, d in self._g.edges(data=True)],
                "clusters": self.clusters(),
            }
