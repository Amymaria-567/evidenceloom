"""Evidence from tables and figures.

A table row becomes a passage that keeps its place: table, caption, column names and cells. A figure
gives only its caption. The picture itself is never read, so values shown only in a chart are missed.
"""
from __future__ import annotations

import re
import warnings
from typing import Any

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)      # papers in JATS XML read well enough as HTML

MAX_TABLES, MAX_ROWS, MAX_COLUMNS = 40, 200, 12
_SKIP = re.compile(r"infobox|navbox|sidebar|metadata|ambox|mbox|toc|vertical-navbox|wikitable-hidden|ltx_equation|ltx_eqn", re.I)
_NUMBER = re.compile(r"\d")


def _text(tag: Tag) -> str:
    return re.sub(r" ([.,;:)%])", r"\1", re.sub(r"\s+", " ", tag.get_text(" "))).replace("( ", "(").strip()


def _grid(table: Tag) -> list[list[tuple[str, bool]]]:
    """Rows of (text, is a heading) cells, with merged cells repeated in every place they cover."""
    rows: list[list[tuple[str, bool]]] = []
    below: dict[int, tuple[int, tuple[str, bool]]] = {}      # column: rows still covered, cell
    for tr in table.find_all("tr"):
        if tr.find_parent("table") is not table:
            continue
        row: list[tuple[str, bool]] = []
        def fill():
            while len(row) in below:
                left, cell = below[len(row)]
                if left > 1:
                    below[len(row)] = (left - 1, cell)
                else:
                    del below[len(row)]
                row.append(cell)
        for td in tr.find_all(["td", "th"], recursive=False):
            fill()
            cell = (_text(td), td.name == "th" or td.find_parent("thead") is not None)
            span = lambda name: min(int(m.group()), 60) if (m := re.match(r"\d+", str(td.get(name) or ""))) else 1
            down = span("rowspan")
            for _ in range(max(1, span("colspan"))):
                if down > 1:
                    below[len(row)] = (down - 1, cell)
                row.append(cell)
        fill()
        if row:
            rows.append(row[:MAX_COLUMNS])
    return rows


def _header_rows(rows: list[list[tuple[str, bool]]]) -> int:
    """How many rows at the top are column names. 0 means that the table has none we can trust."""
    n = 0
    while n < len(rows) - 1 and all(head or not text for text, head in rows[n]):
        n += 1
    if n:
        return n
    if not rows[0]:
        return 0
    # Some papers mark no headings. A first row without numbers above rows with numbers is taken as one.
    first = [t for t, _ in rows[0][1:]]
    later = [t for r in rows[1:4] for t, _ in r[1:]]
    if not first or not all(first) or any(_NUMBER.search(t) for t in first) \
            or sum(bool(_NUMBER.search(t)) for t in later) < len(later) / 2:
        return 0
    n = 1
    while n < len(rows) - 1 and rows[n][0][0] == rows[0][0][0]:     # a heading cell that spans several rows
        n += 1
    return n


def _table(table: Tag, label: str, caption: str) -> list[dict[str, Any]]:
    rows = _grid(table)
    if len(rows) < 3 or max(map(len, rows)) < 2:
        return []
    top = _header_rows(rows)
    if not top:
        return []
    width = max(map(len, rows))
    cell = lambda row, i: row[i][0] if i < len(row) else ""
    columns = [" / ".join(dict.fromkeys(t for t in (cell(r, i) for r in rows[:top]) if t)) for i in range(width)]
    out = []
    for number, row in enumerate(rows[top:top + MAX_ROWS], 1):
        cells = [cell(row, i) for i in range(width)]
        if len({c for c in cells if c}) < 2 or not cells[0] or max(map(len, cells)) > 300:
            continue
        out.append({"kind": "table", "label": label, "caption": caption, "columns": columns, "cells": cells, "row": number})
    return out


def _label(caption: str, kind: str, number: int) -> tuple[str, str]:
    """The paper's own label when the caption starts with one, otherwise a number counted on the page."""
    m = re.match(r"((?:Supplementary |Extended Data )?(?:Table|Fig(?:ure|\.)?)\s*[A-Z]?\d*[A-Z]?(?:\.\d+)?)\s*[.:|–-]*\s*", caption, re.I)
    if m and re.search(r"\d|[IVX]$", m.group(1)):
        return m.group(1).strip(), caption[m.end():].strip()
    return f"{kind} {number}", caption


def read(markup: str) -> list[dict[str, Any]]:
    """Every readable table row and figure caption in a page (HTML) or an open-access paper (JATS XML)."""
    soup = BeautifulSoup(markup, "html.parser")
    for m in soup.find_all("math"):
        m.replace_with(re.sub(r"\\[a-zA-Z]+|[{}$\\]", " ", m.get("alttext") or m.get_text(" ")))
    for tag in soup.select("sup.reference, style, script, annotation, .mw-editsection, .ltx_note, [style*='display:none'], [style*='display: none']"):
        tag.decompose()
    for m in soup.find_all("sup"):      # powers are kept as ^2, and footnote letters are left out
        words = m.get_text().strip()
        m.replace_with(f"^{words}" if re.fullmatch(r"[-−+]?\d+", words) else "")
    for m in soup.find_all(["sub", "i", "b", "em", "strong", "italic", "bold"]):
        m.unwrap()
    soup.smooth()
    out: list[dict[str, Any]] = []
    tables = figures = 0
    for tag in soup.find_all(["table", "fig", "figure"]):
        if tag.name == "table":
            if tables >= MAX_TABLES or tag.find_parent("table") or _SKIP.search(" ".join(tag.get("class") or [])) \
                    or tag.get("role") == "presentation":
                continue
            wrap = tag.find_parent("table-wrap") or tag.find_parent("figure")
            caption = tag.find("caption") or (wrap.find(["caption", "figcaption"]) if wrap else None)
            words = _text(caption) if caption else ""
            if wrap is not None and wrap.name == "table-wrap" and wrap.find("label"):
                words = _text(wrap.find("label")) + ". " + words
            if not words and (heading := tag.find_previous(["h2", "h3", "h4"])):
                words = _text(heading)
            label, words = _label(words, "Table", tables + 1)
            rows = _table(tag, label, words[:300])
            tables += bool(rows)
            out += rows
        elif not tag.find("table"):
            caption = tag.find(["figcaption", "caption"])
            words = _text(caption) if caption else ""
            if tag.name == "fig" and tag.find("label"):
                words = _text(tag.find("label")) + ". " + words
            figures += 1
            label, words = _label(words, "Figure", figures)
            if len(words) >= 40:
                out.append({"kind": "figure", "label": label, "caption": words[:600], "row": None, "columns": [], "cells": []})
    for p in out:
        p["caption"] = p["caption"].rstrip(". ")
        p["text"] = passage(p)
    return out


def _filled(place: dict[str, Any]) -> list[tuple[str, str]]:
    """(column, value) for the cells that say something. A merged cell is given once."""
    pairs = list(zip(place["columns"], place["cells"]))
    return [(c, v) for (_, before), (c, v) in zip(pairs, pairs[1:]) if v and v not in "-–—" and v != before]


def passage(place: dict[str, Any]) -> str:
    """One line that gives a row with its column names, or a figure's caption."""
    if place["kind"] == "figure":
        return place["caption"] + "."
    cells = "; ".join(f"{c or 'value'}: {v}" for c, v in _filled(place))
    return (f"{place['caption']}. " if place["caption"] else "") + f"{place['cells'][0]} ({cells})"


def sentences(place: dict[str, Any]) -> str:
    """The same row in plain sentences, which the checking model reads better than a list of cells."""
    if place["kind"] == "figure":
        return place["caption"] + "."
    return (f"{place['caption']}. " if place["caption"] else "") + " ".join(
        f"For {place['cells'][0]}, the {c or 'value'} is {v}." for c, v in _filled(place))


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def cells_used(place: dict[str, Any], sentence: str) -> list[int]:
    """Columns whose value appears in a sentence, so the report can point at the exact cells."""
    used, low = _numbers(sentence), sentence.lower()
    return [i for i, v in enumerate(place["cells"]) if v and i and
            (_numbers(v) & used if _NUMBER.search(v) else len(v) > 3 and v.lower() in low)]


def numbers_match(sentence: str, evidence: list[str]) -> bool:
    """Whether every number in a sentence also occurs in its evidence."""
    return _numbers(sentence) <= set().union(*map(_numbers, evidence))
