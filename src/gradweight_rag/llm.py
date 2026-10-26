"""Chat-Adapter für OpenAI-kompatible APIs (OpenAI, Ollama, vLLM, LiteLLM)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from .errors import ConfigurationError, LLMError, TransportError
from .transport import (
    Transport,
    UrllibTransport,
    post_json_with_retries,
    secret_from_env,
    validate_base_url,
)

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


class ChatModel(Protocol):
    @property
    def model_id(self) -> str: ...

    def complete(self, messages: Sequence[ChatMessage], *, json_mode: bool = False) -> str: ...


class OpenAICompatibleChat:
    """``POST {base_url}/chat/completions`` mit Timeout, Retries und strikter Prüfung.

    Beispiel-``base_url``: ``http://localhost:11434/v1`` (Ollama),
    ``http://localhost:8000/v1`` (vLLM), ``https://api.openai.com/v1``.
    ``json_mode`` setzt ``response_format: {"type": "json_object"}``.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        api_key_env: str | None = None,
        transport: Transport | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        temperature: float = 0.0,
        max_tokens: int = 800,
        seed: int | None = None,
    ) -> None:
        if not model:
            raise ConfigurationError("model darf nicht leer sein")
        if timeout <= 0 or max_tokens < 1 or not 0.0 <= temperature <= 2.0:
            raise ConfigurationError("Ungültige Parameter für OpenAICompatibleChat")
        self.base_url = validate_base_url(base_url)
        self.model = model
        self._api_key = api_key if api_key is not None else secret_from_env(api_key_env)
        self.transport = transport or UrllibTransport()
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed

    def __repr__(self) -> str:
        return f"OpenAICompatibleChat(base_url={self.base_url!r}, model={self.model!r})"

    @property
    def model_id(self) -> str:
        return self.model

    def complete(self, messages: Sequence[ChatMessage], *, json_mode: bool = False) -> str:
        if not messages:
            raise ConfigurationError("Mindestens eine Nachricht erforderlich")
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if self.seed is not None:
            payload["seed"] = self.seed
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        try:
            response = post_json_with_retries(
                self.transport,
                f"{self.base_url}/chat/completions",
                payload,
                headers=headers,
                timeout=self.timeout,
                max_retries=self.max_retries,
            )
        except TransportError as exc:
            raise LLMError(f"Sprachmodell nicht verfügbar: {exc}") from exc
        return parse_chat_response(response)


def parse_chat_response(response: object) -> str:
    """Liest ``choices[0].message.content`` und prüft die Struktur strikt."""
    if not isinstance(response, Mapping):
        raise LLMError("Antwort ist kein JSON-Objekt")
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise LLMError("Antwort ohne 'choices'")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise LLMError("Antwort wurde wegen max_tokens abgeschnitten")
    message = choice.get("message")
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
        raise LLMError("Antwort ohne Textinhalt")
    content: str = message["content"]
    return content
