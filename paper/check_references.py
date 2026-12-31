"""Fetch the record behind every reference of the paper from its DOI, and check that the title is the expected one.

Writes references.json, which the paper is built from, so no author list or year is typed by hand.
Run: python paper/check_references.py
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

# number in the paper: (DOI, the first words of the title it must have, venue if the record gives none)
REFERENCES = {
    1: ("10.48550/arXiv.2005.11401", "Retrieval-Augmented Generation for Knowledge-Intensive", "Advances in Neural Information Processing Systems 33"),
    2: ("10.18653/v1/2024.naacl-long.347", "Assisting in Writing Wikipedia-like Articles", ""),
    3: ("10.18653/v1/2024.emnlp-main.554", "Into the Unknown Unknowns", ""),
    4: ("10.48550/arXiv.2409.13740", "Language agents achieve superhuman synthesis", "arXiv preprint"),
    5: ("10.1038/s41586-025-10072-4", "Synthesizing scientific literature", ""),
    6: ("10.18653/v1/2023.emnlp-main.398", "Enabling Large Language Models to Generate Text", ""),
    7: ("10.18653/v1/N19-1423", "BERT", ""),
    8: ("10.18653/v1/D19-1410", "Sentence-BERT", ""),
    9: ("10.1186/s12859-019-2789-2", "Neural sentence embedding models", ""),
    10: ("10.48550/arXiv.2406.10746", "SparseCL", "arXiv preprint"),
    11: ("10.18653/v1/N18-1101", "A Broad-Coverage Challenge Corpus", ""),
    12: ("10.48550/arXiv.2004.09297", "MPNet", "Advances in Neural Information Processing Systems 33"),
    13: ("10.48550/arXiv.1907.11692", "RoBERTa", "arXiv preprint"),
    14: ("10.48550/arXiv.2505.09388", "Qwen3 Technical Report", "arXiv preprint"),
    15: ("10.18653/v1/2020.emnlp-main.609", "Fact or Fiction", ""),
    16: ("10.18653/v1/D19-1259", "PubMedQA", ""),
    17: ("10.18653/v1/N19-1300", "BoolQ", ""),
    18: ("10.1145/3746252.3761471", "SQuAI", ""),
}
norm = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())


def fetch(item):
    number, (doi, title, venue) = item
    try:
        r = requests.get(f"https://doi.org/{doi}", headers={"Accept": "application/vnd.citationstyles.csl+json"}, timeout=40)
        r.raise_for_status()
        d = r.json()
    except (requests.RequestException, ValueError) as e:
        return {"n": number, "doi": doi, "error": f"{type(e).__name__} {getattr(getattr(e, 'response', None), 'status_code', '')}"}
    one = lambda v: v[0] if isinstance(v, list) and v else v or ""
    dates = [d[k]["date-parts"][0][0] for k in ("published-print", "issued", "published") if d.get(k, {}).get("date-parts", [[None]])[0][0]]
    return {"n": number, "doi": doi, "title": re.sub(r"<[^>]+>|\s+", " ", one(d["title"])).strip(),
            "ok": norm(one(d["title"])).startswith(norm(title)),
            "authors": [(a.get("given", ""), a.get("family") or a.get("literal", "")) for a in d.get("author", [])],
            "year": int(dates[0]) if dates else None, "venue": venue or one(d.get("container-title")),
            "volume": d.get("volume"), "issue": d.get("issue"), "pages": d.get("page")}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(__file__).parent / "references.json"
    good = {r["n"]: r for r in (json.loads(path.read_text(encoding="utf-8")) if path.exists() else [])
            if r.get("ok") and r["doi"] == REFERENCES.get(r["n"], ("",))[0]}       # only missing ones are asked for again
    with ThreadPoolExecutor(2) as pool:
        good.update({r["n"]: r for r in pool.map(fetch, [i for i in REFERENCES.items() if i[0] not in good])})
    rows = [good[n] for n in REFERENCES]
    for r in rows:
        if "error" in r:
            print("ERROR", r)
            continue
        print("OK   " if r["ok"] else "CHECK", r["n"], "|", r["title"][:75], "|", r["year"], "|", r["venue"][:60], "|", r["volume"], r["issue"], r["pages"],
              "|", "; ".join(f"{g} {f}" for g, f in r["authors"][:3]), len(r["authors"]))
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
