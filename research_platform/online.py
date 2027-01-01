"""Free online language models, tried in turn, with the local model as the last resort.

Only free offers are listed. Groq and Google answer without a payment method on the account, and on
OpenRouter only models whose price is zero are asked for. A key is read from its own file outside the
project folder each time it is needed. It is sent to its own service only, and never logged or saved.
"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests

from .config import Settings
from .llm import LLMError, LocalLLM

KEYS = Path.home() / "evidenceloom-keys"

# "data" is what the page tells the reader about each service. Limits and terms were read in the
# services' own documentation on 2026-12-30 and can change.
SERVICES: dict[str, dict[str, Any]] = {
    "groq": {
        "name": "Groq", "url": "https://api.groq.com/openai/v1", "file": "groq.txt",
        "models": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],
        "extra": lambda m: {"reasoning_effort": "low" if "gpt-oss" in m else "none", "include_reasoning": False},
        "data": "Groq says it does not normally keep what you send."},
    "gemini": {
        "name": "Google Gemini", "url": "https://generativelanguage.googleapis.com/v1beta/openai", "file": "gemini.txt",
        "models": ["gemini-3.8-flash", "gemini-3.5-flash-lite"], "extra": lambda m: {"reasoning_effort": "low"},
        "data": "On the free tier, Google may use what you send to improve its products, and people may read it."},
    "openrouter": {
        "name": "OpenRouter", "url": "https://openrouter.ai/api/v1", "file": "openrouter.txt",
        "models": None,     # the free ones change often, so they are looked up
        "extra": lambda m: {"reasoning": {"effort": "low", "exclude": True}, "provider": {"max_price": {"prompt": 0, "completion": 0}}},
        "data": "OpenRouter passes it to other companies, and some of those may train on it."},
}
# Automatic picks by fixed rules on the wording of the question. They follow the size and purpose of each model and
# were not tuned or measured. Every list is an order of preference among Groq's models, and the services keep their order.
ROUTES: dict[str, dict[str, Any]] = {
    "private": {"why": "the question looks personal, and those stay on this computer", "first": None},
    "technical": {"why": "the question is about programming or mathematics", "first": "qwen/qwen3.8-27b"},
    "lookup": {"why": "the question is a short factual one, which a small, quick model can answer", "first": "openai/gpt-oss-20b"},
    "evidence": {"why": "the question needs evidence to be weighed or explained, which suits the largest model", "first": "openai/gpt-oss-120b"},
}
_PERSON = re.compile(r"(?<!type )(?<!war )(?<!stage )\b(i|i'm|i've|me|my|mine|myself)\b", re.I)      # any such word counts
_GROUP = re.compile(r"\b(we|our|ours)\b", re.I)      # these count together with a sensitive word
_SENSITIVE = re.compile(
    r"\b(diagnos\w*|symptom\w*|disease|illness|sick|pain|pregnan\w*|medic\w*|tablets?|pills?|dose|doctor|hospital|therap\w*|depress\w*|anxi\w*|"
    r"suicid\w*|cancer|diabet\w*|hiv|period|salary|bank|loans?|debts?|tax\w*|credit|insurance|lawyer|arrest\w*|police|court|divorc\w*|"
    r"husband|wife|boyfriend|girlfriend|partner|parents?|mother|father|mom|dad|son|daughter|boss|address|phone|name|age)\b", re.I)
_IDENTIFIER = re.compile(r"[\w.+-]+@[\w-]+\.\w+|(?<!\d)\+?\d(?:[ -]?\d){8,}(?!\d)|\b(password|passport|aadhaar|account number|card number)\b.*\d", re.I)
_TECHNICAL = re.compile(
    r"\b(python|java|javascript|c\+\+|sql|html|css|source code|coding|programming|programmers?|algorithms?|compiler|regex|recursion|big o|"
    r"math\w*|algebra|calculus|equations?|theorem|proof|prove|integrals?|derivatives?|matri(?:x|ces)|probability)\b", re.I)
_LOOKUP = re.compile(r"^(who|when|where|which|what (?:is|are|was|were)|how (?:many|much|old|tall|long|far|big))\b", re.I)
_WEIGH = re.compile(r"\b(compar\w*|versus|vs|than|better|worse|best|effects?|impacts?|causes?|why|risks?|benefits?|evidence|difference|between)\b", re.I)


def route(question: str, deep: bool = False) -> str:
    """Which kind of question this is. The page has no menu to keep a question on this computer, so anything that
    might be personal counts as private, even when that means a slower answer."""
    if _IDENTIFIER.search(question) or _PERSON.search(question) or (_GROUP.search(question) and _SENSITIVE.search(question)):
        return "private"
    if _TECHNICAL.search(question):
        return "technical"
    if not deep and _LOOKUP.match(question.strip()) and len(question.split()) <= 10 and not _WEIGH.search(question):
        return "lookup"
    return "evidence"


_resting: dict[tuple[str, str], float] = {}     # (service, model): when it may be tried again
_free: dict[str, Any] = {"at": 0.0, "models": []}
_lock = threading.Lock()
_closed: dict[str, str] = {}        # services that turned this account down, and why


def key(service: str) -> str | None:
    """The first line of the service's key file, or None."""
    try:
        text = (KEYS / SERVICES[service]["file"]).read_text(encoding="utf-8-sig").strip()
    except OSError:
        return None
    first = text.split("\n")[0].strip().strip('"')
    return first if len(first) >= 20 and " " not in first else None


def status() -> list[dict[str, Any]]:
    """What the page's model menu shows. Holds no part of a key."""
    return [{"id": i, "name": s["name"], "ready": key(i) is not None and i not in _closed, "data": s["data"],
             "problem": _closed.get(i) if key(i) else None} for i, s in SERVICES.items()]


def _openrouter_models() -> list[str]:
    """Free text models that can follow a JSON form, those with the largest makers' names first."""
    with _lock:
        if time.time() - _free["at"] > 6 * 3600:
            try:
                data = requests.get("https://openrouter.ai/api/v1/models", timeout=10).json()["data"]
            except (requests.RequestException, ValueError, KeyError) as e:
                raise LLMError("OpenRouter's list of free models could not be read") from e
            zero = lambda m: all(float(v or 0) == 0 for v in m["pricing"].values() if isinstance(v, (str, int, float)))
            good = [m["id"] for m in data if m["id"].endswith(":free") and not m["id"].startswith("~") and zero(m)
                    and not re.search(r"-[0-7](\.\d+)?b\b", m["id"])     # no larger than the local model
                    and "structured_outputs" in m.get("supported_parameters", [])
                    and m["architecture"]["output_modalities"] == ["text"]]
            liked = ("z-ai/", "nvidia/", "google/", "qwen/", "openai/", "meta-llama/")
            _free.update(at=time.time(), models=sorted(good, key=lambda i: not i.startswith(liked))[:4])
        return _free["models"]


def fits(value: Any, schema: dict) -> bool:
    """Whether an answer has the form that was asked for. Not every free model guarantees it."""
    if "enum" in schema:
        return value in schema["enum"]
    kind = schema.get("type")
    if kind == "object":
        return isinstance(value, dict) and all(k in value for k in schema["required"]) \
            and all(fits(value[k], s) for k, s in schema["properties"].items())
    if kind == "array":
        return isinstance(value, list) and len(value) >= schema.get("minItems", 0) and all(fits(v, schema["items"]) for v in value)
    return {"string": isinstance(value, str), "integer": isinstance(value, int) and not isinstance(value, bool),
            "boolean": isinstance(value, bool)}.get(kind, True)


class FreeLLM(LocalLLM):
    """The same `ask` and `stream` as LocalLLM. choice is "auto", one service's id, or "local".

    With "auto" and a question, the kind of question decides which model is asked first.
    """

    def __init__(self, settings: Settings, choice: str = "auto", question: str = "", deep: bool = False):
        super().__init__(settings)
        self.choice = choice
        self.kind = route(question, deep) if choice == "auto" and question else None
        self._told = False
        self.on_note: Callable[[str], None] | None = None      # told when a service is skipped

    def _services(self) -> list[str]:
        if self.kind == "private":
            return []
        chosen = list(SERVICES) if self.choice == "auto" else [self.choice] if self.choice in SERVICES else []
        return [s for s in chosen if key(s) and s not in _closed]

    def _ordered(self, models: list[str]) -> list[str]:
        """The model that suits the question first, and then the others in their usual order."""
        first = ROUTES[self.kind]["first"] if self.kind else None
        return sorted(models, key=lambda m: m != first)

    def picked(self) -> dict[str, str] | None:
        """What Automatic decided, for the report. None when the reader chose the model."""
        return {"kind": self.kind, "why": ROUTES[self.kind]["why"], "first": ROUTES[self.kind]["first"] or self.s.llm_file} if self.kind else None

    def available(self) -> bool:
        return bool(self._services()) or super().available()

    def ask(self, purpose: str, system: str, user: str, schema: dict | None = None, max_tokens: int = 1500) -> Any:
        body = {"max_tokens": max_tokens + 1000}        # room for the model's own thinking
        if schema:
            user += "\n\nAnswer with JSON only, in this form:\n" + json.dumps(schema)
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": schema}}

        def read(text: str) -> Any:
            if not schema:
                return text
            found = re.search(r"\{.*\}", text, re.S)
            value = json.loads(found.group()) if found else None
            if not fits(value, schema):
                raise ValueError
            return value
        done, value = self._online(purpose, system, user, body, read)
        return value if done else super().ask(purpose, system, user.split("\n\nAnswer with JSON only, in this form:")[0], schema, max_tokens)

    def stream(self, purpose: str, system: str, user: str, on_text: Callable[[str], None] | None = None,
               max_tokens: int = 220, grammar: str | None = None) -> str:
        def read(text: str) -> str:
            text = tidy(text)
            if grammar and not re.search(r"\[\d", text):       # an answer without citations is of no use here
                raise ValueError
            return text
        done, text = self._online(purpose, system, user, {"max_tokens": max_tokens + 1000}, read, on_text)
        return text if done else super().stream(purpose, system, user, on_text, max_tokens, grammar)

    def _online(self, purpose: str, system: str, user: str, extra: dict, read: Callable[[str], Any],
                on_text: Callable[[str], None] | None = None) -> tuple[bool, Any]:
        """(True, answer) from the first free model that gives one, or (False, None)."""
        if self.kind and not self._told:
            self._told = True
            self._note(f"Automatic model choice: {ROUTES[self.kind]['why']}.")
        for service in self._services():
            s, secret = SERVICES[service], key(service)
            try:
                models = self._ordered(s["models"] or _openrouter_models())
            except LLMError as e:
                self._note(f"{e}.")
                continue
            for model in models:
                if _resting.get((service, model), 0) > time.time():
                    continue
                body = {"model": model, "temperature": 0, "stream": True, **extra, **s["extra"](model),
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
                start = time.time()
                try:
                    text, first = self._post(s["url"], secret, body, on_text)
                    value = read(text)
                except _Refused as e:
                    # A minute's limit passes soon. A day's limit, a wrong key or a missing model does not.
                    _resting[service, model] = time.time() + e.wait
                    self._note(f"{s['name']} could not answer with {model} ({e}), so the next model is used.")
                    if e.closed:
                        _closed[service] = str(e)
                    if e.whole_service:
                        for m in models:
                            _resting[service, m] = time.time() + e.wait
                        break
                    continue
                except (ValueError, requests.RequestException) as e:
                    self._note(f"{s['name']} gave no usable answer with {model} ({type(e).__name__}), so the next model is used.")
                    continue
                self.calls.append({"purpose": purpose, "seconds": round(time.time() - start, 2), "first_word": round(first - start, 2),
                                   "input_tokens": None, "output_tokens": None, "service": s["name"], "model": model})
                return True, value
        return False, None

    def _note(self, message: str) -> None:
        if self.on_note:
            self.on_note(message)

    @staticmethod
    def _post(url: str, secret: str, body: dict, on_text: Callable[[str], None] | None) -> tuple[str, float]:
        text, first = "", None
        with requests.post(url + "/chat/completions", json=body, stream=True, timeout=(8, 45), allow_redirects=False,
                           headers={"Authorization": f"Bearer {secret}"}) as r:
            if not r.ok:
                raise _Refused(r)
            r.encoding = "utf-8"
            for line in r.iter_lines():
                if not line.startswith(b"data: ") or line == b"data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if data.get("error"):
                    raise ValueError("the service stopped in the middle")
                piece = (data["choices"][0].get("delta", {}).get("content") or "") if data.get("choices") else ""
                if piece:
                    first = first or time.time()
                    text += piece
                    if on_text:
                        on_text(tidy(text))
        return text, first or time.time()


class _Refused(Exception):
    """An error answer. Its text is not repeated, because some services quote part of the key in it."""

    def __init__(self, r: requests.Response):
        code = r.status_code
        self.whole_service = code in (401, 403)
        try:
            after = float(r.headers.get("retry-after", ""))
        except ValueError:
            after = 0
        reason, self.wait = {401: ("the key was not accepted", 300), 403: ("the key was not accepted", 300),
                             402: ("it would cost money", 86400), 404: ("the model is gone", 86400),
                             413: ("the text was too long for the free limit", 0),
                             429: ("it is busy or its free limit is reached", after or 60)}.get(code, (f"error {code}", 60))
        # Google does not offer its free tier to every account, and then answers only for money.
        self.closed = code == 403 and "free tier is not available" in r.text
        super().__init__("its free tier is not offered to this account" if self.closed else reason)


def tidy(text: str) -> str:
    """Bring citations and layout into the form the reports use: plain sentences ending in [1] or [1, 3]."""
    text = re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).translate(str.maketrans("【】", "[]"))
    text = re.sub(r"\*\*|__|^\s*(?:[-*•]|\d+[.)])\s+", "", text, flags=re.M)
    text = re.sub(r"\[(?:fact|source)s? ", "[", text, flags=re.I)

    def spell_out(m: re.Match) -> str:       # [1-3] means [1, 2, 3]
        a, b = int(m[1]), int(m[2])
        return ", ".join(map(str, range(a, b + 1))) if a < b < a + 10 else m[0]
    return re.sub(r"\[[\d\s,\-\u2010-\u2013]+\]", lambda m: re.sub(r"(\d+)\s*[\-\u2010-\u2013]\s*(\d+)", spell_out, m[0]), text).strip()
