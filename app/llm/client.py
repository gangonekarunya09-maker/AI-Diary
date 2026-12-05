"""HTTP client for a llama.cpp ``llama-server`` instance.

Only the OpenAI-compatible surface that llama-server exposes is used, so the
manager stays independent of any particular model or front-end.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Iterable, Iterator


class LlamaHTTPError(RuntimeError):
    """The server answered with an error or could not be reached."""


@dataclass
class ChatMessage:
    role: str
    content: str

    def as_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


def _payload(
    messages: Iterable[ChatMessage | dict],
    *,
    temperature: float,
    max_tokens: int,
    stream: bool,
    stop: list[str] | None,
) -> bytes:
    normalised = [m.as_dict() if isinstance(m, ChatMessage) else dict(m) for m in messages]
    body = {
        "messages": normalised,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stop:
        body["stop"] = stop
    return json.dumps(body).encode("utf-8")


def _request(url: str, body: bytes, timeout: float) -> urllib.request.Request:
    return urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )


def health(port: int, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/health", timeout=timeout
        ) as response:
            data = json.loads(response.read().decode("utf-8") or "{}")
        return str(data.get("status", "")).lower() in {"ok", "no slot available"}
    except (urllib.error.URLError, OSError, ValueError):
        return False


def chat(
    port: int,
    messages: Iterable[ChatMessage | dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 240.0,
    stop: list[str] | None = None,
) -> str:
    body = _payload(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=False,
        stop=stop,
    )
    request = _request(
        f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise LlamaHTTPError(f"server returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LlamaHTTPError(f"server unreachable: {exc}") from exc
    except ValueError as exc:
        raise LlamaHTTPError("server returned invalid JSON") from exc
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LlamaHTTPError("unexpected response shape") from exc


def stream_chat(
    port: int,
    messages: Iterable[ChatMessage | dict],
    *,
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 240.0,
    stop: list[str] | None = None,
) -> Iterator[str]:
    """Yield content deltas from a streaming chat completion."""
    body = _payload(
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        stop=stop,
    )
    request = _request(
        f"http://127.0.0.1:{port}/v1/chat/completions", body, timeout
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise LlamaHTTPError(f"server returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LlamaHTTPError(f"server unreachable: {exc}") from exc

    with response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                return
            try:
                event = json.loads(data)
            except ValueError:
                continue
            choices = event.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            piece = delta.get("content")
            if piece:
                yield piece
