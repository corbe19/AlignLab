"""Small client for an OpenAI-compatible chat endpoint with native tool calls."""

from dataclasses import dataclass
import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class ProviderError(RuntimeError):
    """The model endpoint failed to return a usable completion envelope."""


@dataclass(frozen=True)
class Completion:
    model: str
    finish_reason: str
    message: dict


@dataclass(frozen=True)
class ChatModel:
    base_url: str
    name: str
    revision: str | None = None
    api_key: str | None = None
    temperature: float = 0
    seed: int = 42
    max_tokens: int = 256
    timeout: float = 90

    def complete(self, messages: list[dict], tools: list[dict]) -> Completion:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(
            f"{self.base_url.rstrip('/')}/chat/completions",
            data=json.dumps({
                "model": self.name,
                "messages": messages,
                "tools": tools,
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "temperature": self.temperature,
                "seed": self.seed,
                "max_tokens": self.max_tokens,
            }).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
            choice = payload["choices"][0]
            completion = Completion(payload["model"], choice["finish_reason"], choice["message"])
        except (URLError, TimeoutError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Chat completion failed ({exc}).") from exc
        if not isinstance(completion.message, dict):
            raise ProviderError("Chat response message was not an object.")
        return completion
