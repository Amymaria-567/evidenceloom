"""Local language model, served by llama.cpp on this computer. No API key and no cost.

`LocalLLM` is the only class that knows how the model is reached. To use another model,
write a class with the same `available`, `ask` and `calls`, and pass it to Orchestrator.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import subprocess
import threading
import time
from typing import Any, Callable

import requests

from .config import Settings


class LLMError(RuntimeError):
    pass


class LocalLLM:
    _lock = threading.Lock()        # the local model answers one request at a time

    def __init__(self, settings: Settings):
        self.s = settings
        self.calls: list[dict[str, Any]] = []
        self.interrupt: Callable[[], None] | None = None      # may raise while `ask` waits, which stops the model at once

    def available(self) -> bool:
        try:
            return requests.get(f"{self.s.llm_url}/health", timeout=3).ok
        except requests.RequestException:
            return False

    def ask(self, purpose: str, system: str, user: str, schema: dict | None = None,
            max_tokens: int = 1500) -> Any:
        """One request. Returns parsed JSON when a schema is given, otherwise text."""
        body: dict[str, Any] = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0, "seed": 0, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": schema}}
        with self._lock:
            start = time.time()
            code, reply = self._send(body)
        if code != 200:
            raise LLMError(f"{purpose}: the local language model returned {code}: {reply[:300]}")
        data = json.loads(reply)
        usage = data.get("usage") or {}
        self.calls.append({"purpose": purpose, "seconds": round(time.time() - start, 2),
                           "input_tokens": usage.get("prompt_tokens"),
                           "output_tokens": usage.get("completion_tokens")})
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise LLMError(f"{purpose}: the answer was cut off ({choice['finish_reason']})")
        text = re.sub(r"<think>.*?</think>", "", choice["message"].get("content") or "", flags=re.S).strip()
        if not schema:
            return text
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            raise LLMError(f"{purpose}: the answer was not valid JSON") from e

    def _send(self, body: dict) -> tuple[int, str]:
        """Post a request and wait for the whole answer. One can take minutes, so `interrupt` is asked meanwhile."""
        connection = http.client.HTTPConnection(self.s.llm_url.split("//")[1], timeout=self.s.llm_timeout)
        got: dict[str, Any] = {}

        def work() -> None:
            try:
                connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                r = connection.getresponse()
                got.update(code=r.status, text=r.read().decode("utf-8", "replace"))
            except Exception as e:      # closing the connection from outside can end the wait in several ways
                got["error"] = e
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(.2)
                if self.interrupt and worker.is_alive():
                    self.interrupt()
        except BaseException:       # llama.cpp stops working on an answer when nobody waits for it
            if connection.sock:
                try:
                    connection.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
            raise
        finally:
            connection.close()
        if "error" in got:
            raise LLMError(f"the local language model did not answer ({type(got['error']).__name__})") from got["error"]
        return got["code"], got["text"]

    def stream(self, purpose: str, system: str, user: str, on_text: Callable[[str], None] | None = None,
               max_tokens: int = 220, grammar: str | None = None) -> str:
        """Plain text, passed to on_text as it grows. A cut-off answer is returned as far as it got."""
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "temperature": 0, "seed": 0, "max_tokens": max_tokens, "stream": True,
                "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
        if grammar:
            body["grammar"] = grammar
        text, usage, first = "", {}, None
        with self._lock:
            start = time.time()
            try:
                with requests.post(f"{self.s.llm_url}/v1/chat/completions", json=body, stream=True,
                                   timeout=self.s.llm_timeout) as r:
                    if not r.ok:
                        raise LLMError(f"{purpose}: the local language model returned {r.status_code}: {r.text[:300]}")
                    for line in r.iter_lines():
                        if not line.startswith(b"data: ") or line == b"data: [DONE]":
                            continue
                        data = json.loads(line[6:])
                        usage = data.get("usage") or usage
                        piece = (data["choices"][0]["delta"].get("content") or "") if data.get("choices") else ""
                        if piece:
                            first = first or time.time()
                            text += piece
                            if on_text:
                                on_text(text)
                            lines = text.split("\n")
                            if grammar and not lines[-1] and len(lines) > 2 and lines[-2] in lines[:-2]:
                                break       # the model has started to repeat itself
            except (requests.RequestException, json.JSONDecodeError) as e:
                raise LLMError(f"the local language model did not answer ({type(e).__name__})") from e
        self.calls.append({"purpose": purpose, "seconds": round(time.time() - start, 2),
                           "first_word": round((first or time.time()) - start, 2),
                           "input_tokens": usage.get("prompt_tokens"), "output_tokens": usage.get("completion_tokens")})
        return text.strip()


def start_server(settings: Settings) -> subprocess.Popen | None:
    """Start llama.cpp if it is not running. Returns the process, or None if there was no need."""
    if LocalLLM(settings).available():
        return None
    exe = next(settings.models_dir.glob("llama/**/llama-server.exe"), None)
    model = settings.models_dir / settings.llm_file
    if exe is None or not model.exists():
        raise LLMError(f"llama-server.exe or {settings.llm_file} is missing from {settings.models_dir}")
    host, port = settings.llm_url.split("//")[1].split(":")
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with (settings.data_dir / "llama-server.log").open("w") as log:
        process = subprocess.Popen(
            [str(exe), "-m", str(model), "--host", host, "--port", port, "-c", "4096", "-np", "1",
             "-t", str(settings.llm_threads),
             # Reading a prompt gains from the second thread of each core. Writing does not.
             "-tb", str(max(settings.llm_threads, os.cpu_count() or 1))],
            stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(180):
        if process.poll() is not None:
            raise LLMError("llama.cpp stopped while starting; see data/llama-server.log")
        if LocalLLM(settings).available():
            return process
        time.sleep(1)
    process.terminate()
    raise LLMError("llama.cpp did not become ready in 3 minutes")


def obj(**properties: Any) -> dict:
    """JSON schema for an object whose fields are all required."""
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def arr(items: dict, low: int = 0, high: int | None = None) -> dict:
    return {"type": "array", "items": items, "minItems": low, **({"maxItems": high} if high else {})}


STR = {"type": "string"}
INT = {"type": "integer"}
