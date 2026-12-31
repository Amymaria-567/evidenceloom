"""Semantic verification accuracy on SciFact.

Each item pairs an expert-written claim with a sentence from a paper. The expert label says
whether the sentence supports the claim, contradicts it, or neither. Thresholds are chosen
on the training split and scored once on the development split.

Run: python -m evaluation.verification
"""
from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np

from research_platform.config import Settings
from research_platform.nlp import NLP

HERE = Path(__file__).parent
DATA = HERE / "datasets" / "scifact" / "data"
OUT = HERE / "results"
LABELS = ["support", "contradict", "neither"]
TUNE_PER_CLASS = 60


def load(split: str) -> list[dict]:
    corpus = {}
    for line in (DATA / "corpus.jsonl").open(encoding="utf-8"):
        doc = json.loads(line)
        corpus[doc["doc_id"]] = doc["abstract"]
    items = []
    for line in (DATA / f"claims_{split}.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        for doc_id in c["cited_doc_ids"]:
            sentences, evidence = corpus[doc_id], c["evidence"].get(str(doc_id))
            if evidence:
                for e in evidence:
                    items.append({"claim": c["claim"], "doc": doc_id, "label": e["label"].lower(),
                                  "sentence": " ".join(sentences[i].strip() for i in e["sentences"])})
            else:
                items.append({"claim": c["claim"], "doc": doc_id, "label": "neither", "options": sentences})
    seen, unique = set(), []
    for item in items:
        key = (item["claim"], item.get("sentence", item["doc"]))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def score(items: list[dict], nlp: NLP) -> None:
    """Add word overlap, cosine and NLI probabilities to every item."""
    for item in items:      # a hard "neither": the closest sentence of a paper with no evidence
        if "options" in item:
            options = [s.strip() for s in item.pop("options")]
            item["sentence"] = options[int(np.argmax(nlp.embed(options) @ nlp.embed([item["claim"]])[0]))]
    a, b = nlp.embed([i["claim"] for i in items]), nlp.embed([i["sentence"] for i in items])
    forward = nlp.nli([(i["sentence"], i["claim"]) for i in items])
    backward = nlp.nli([(i["claim"], i["sentence"]) for i in items])
    for item, va, vb, f, r in zip(items, a, b, forward, backward):
        wa, wb = (set(re.findall(r"[a-z0-9]+", item[k].lower())) for k in ("claim", "sentence"))
        item.update(overlap=len(wa & wb) / len(wa | wb), cosine=float(va @ vb),
                    agree=float(max(f[0], r[0])), conflict=float((f[2] + r[2]) / 2))


def by_similarity(items: list[dict], field: str, params: tuple) -> list[str]:
    """Best case for similarity alone: any two cut points, with the labels in any order."""
    low, high, names = params
    return [names[0] if i[field] < low else names[1] if i[field] < high else names[2] for i in items]


def by_nli(items: list[dict], params: tuple) -> list[str]:
    gate, cut = params
    out = []
    for i in items:     # the same rule as VerificationAgent
        if i["cosine"] < gate:
            out.append("neither")
        elif i["conflict"] >= cut and i["conflict"] > i["agree"]:
            out.append("contradict")
        else:
            out.append("support" if i["agree"] >= cut else "neither")
    return out


def metrics(gold: list[str], got: list[str]) -> dict:
    result = {"accuracy": float(np.mean([g == p for g, p in zip(gold, got)])), "per_class": {}}
    for label in LABELS:
        tp = sum(g == p == label for g, p in zip(gold, got))
        precision, recall = tp / max(1, got.count(label)), tp / max(1, gold.count(label))
        result["per_class"][label] = {"precision": precision, "recall": recall,
                                      "f1": 2 * precision * recall / max(1e-9, precision + recall)}
    result["macro_f1"] = float(np.mean([v["f1"] for v in result["per_class"].values()]))
    result["confusion"] = [[sum(g == a and p == b for g, p in zip(gold, got)) for b in LABELS] for a in LABELS]
    return result


def interval(items: list[dict], gold: list[str], got: list[str], key: str) -> list[float]:
    rng = np.random.default_rng(0)
    values, groups = [], {}
    for i, item in enumerate(items):    # resample whole claims, as one claim can have several items
        groups.setdefault(item["claim"], []).append(i)
    groups = list(groups.values())
    for _ in range(1000):
        idx = [i for g in rng.integers(0, len(groups), len(groups)) for i in groups[g]]
        values.append(metrics([gold[i] for i in idx], [got[i] for i in idx])[key])
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    from itertools import permutations
    start = time.time()
    s = Settings()
    nlp = NLP(s)
    rng = random.Random(0)
    train, test = load("train"), load("dev")
    tune = [i for label in LABELS
            for i in rng.sample([t for t in train if t["label"] == label], TUNE_PER_CLASS)]
    score(tune, nlp)
    score(test, nlp)
    gold_tune, gold = [i["label"] for i in tune], [i["label"] for i in test]

    methods = {}
    for name, field in (("word overlap", "overlap"), ("embedding similarity", "cosine")):
        cuts = sorted(np.percentile([i[field] for i in tune], range(0, 101, 5)))
        grid = [(lo, hi, order) for lo in cuts for hi in cuts if lo <= hi for order in permutations(LABELS)]
        methods[name] = (lambda items, p, f=field: by_similarity(items, f, p), grid)
    grid = [(g, c) for g in (0, .3, .4, .5, .6, .7) for c in (.3, .4, .5, .6, .7, .8, .9)]
    methods["embedding + NLI (tuned)"] = (by_nli, grid)
    methods["embedding + NLI (platform defaults)"] = (by_nli, [(s.similarity_threshold, s.nli_threshold)])

    results = {}
    for name, (predict, grid) in methods.items():
        best = max(grid, key=lambda p: metrics(gold_tune, predict(tune, p))["macro_f1"])
        got = predict(test, best)
        results[name] = {"parameters": [float(x) if not isinstance(x, tuple) else list(x) for x in best],
                         **metrics(gold, got), "accuracy_ci": interval(test, gold, got, "accuracy"),
                         "macro_f1_ci": interval(test, gold, got, "macro_f1")}
        r = results[name]
        print(f"{name:38s} accuracy {r['accuracy']:.3f}  macro-F1 {r['macro_f1']:.3f}  {r['parameters']}")
    cosine = {k: {"mean": float(np.mean(v)), "sd": float(np.std(v)), "n": len(v)} for k in LABELS
              if (v := [i["cosine"] for i in test if i["label"] == k])}
    print("mean cosine by label:", {k: round(v["mean"], 3) for k, v in cosine.items()})
    OUT.mkdir(exist_ok=True)
    (OUT / "verification.json").write_text(json.dumps({
        "dataset": "SciFact dev", "test_items": len(test), "tuning_items": len(tune),
        "embedding_model": s.embedding_model, "nli_model": s.nli_model, "methods": results,
        "cosine_by_label": cosine, "seconds": round(time.time() - start, 1), "items": test}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
