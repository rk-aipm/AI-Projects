from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Dict, Any

from openai import OpenAI


@dataclass
class ChatMessage:
    role: str
    content: str


class LLMClient:
    """LLM client with OpenAI provider.

    Expects `OPENAI_API_KEY` to be set in environment.
    """

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self._client = OpenAI()

    def chat(self, messages: List[ChatMessage]) -> str:
        api_messages: List[Dict[str, Any]] = [
            {"role": m.role, "content": m.content} for m in messages
        ]
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=api_messages,
            temperature=0.6,
        )
        return resp.choices[0].message.content or ""

    def ask(self, prompt: str, system_prompt: str | None = None) -> str:
        messages: List[ChatMessage] = []
        if system_prompt:
            messages.append(ChatMessage(role="system", content=system_prompt))
        messages.append(ChatMessage(role="user", content=prompt))
        return self.chat(messages)