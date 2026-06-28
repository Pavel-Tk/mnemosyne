"""Minimal async OpenRouter client.

Model-per-task (extractor / evaluator / consolidator) is chosen by the caller.
`complete_json` robustly parses a JSON object out of the model reply (handles code
fences and surrounding prose), since not every model honors response_format.
"""

from __future__ import annotations

import json
from typing import Any, Optional

import httpx


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, api_key: str, base_url: str = "https://openrouter.ai/api/v1",
                 timeout: float = 120.0):
        if not api_key:
            raise LLMError("OpenRouter API key is empty")
        self._base_url = base_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/mnemosyne-memory",
            "X-Title": "Mnemosyne",
        }
        self._timeout = timeout

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 2048,
        response_format: Optional[dict] = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(f"{self._base_url}/chat/completions",
                                     headers=self._headers, json=payload)
            if resp.status_code != 200:
                raise LLMError(f"OpenRouter {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
        try:
            return data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError) as e:
            raise LLMError(f"unexpected response shape: {json.dumps(data)[:500]}") from e

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> Any:
        text = await self.complete(
            messages, model=model, temperature=temperature, max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return _extract_json(text)


def _extract_json(text: str) -> Any:
    """Best-effort: parse the first balanced JSON object/array in `text`."""
    text = text.strip()
    # strip ```json ... ``` fences
    if text.startswith("```"):
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # scan for the first balanced { } or [ ]
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
    raise LLMError(f"could not parse JSON from model reply: {text[:300]}")
