from __future__ import annotations

from collections.abc import Sequence

import pytest

from gradweight_rag import (
    AccessPolicy,
    ChatMessage,
    Chunk,
    ConfigurationError,
    ExtractiveGenerator,
    LLMError,
    LLMGenerator,
    OpenAICompatibleChat,
)
from gradweight_rag.generation import EXTRACTIVE_LABEL
from gradweight_rag.llm import parse_chat_response
from gradweight_rag.text import split_sentences

from .http_util import Scripted, serve

POLICY = AccessPolicy.create("intern", groups=["a"])
SOURCES = [
    Chunk(
        chunk_id="c1",
        doc_id="ferien.md",
        text="Mitarbeitende haben Anspruch auf 25 Arbeitstage Ferien pro Kalenderjahr. "
        "Lernende haben Anspruch auf 30 Arbeitstage.",
        policy=POLICY,
        heading_path=("Ferienanspruch",),
    ),
    Chunk(
        chunk_id="c2",
        doc_id="spesen.md",
        text="- Mittagessen: höchstens CHF 35\n- Abendessen: höchstens CHF 50",
        policy=POLICY,
    ),
]


def _chat_reply(content: str, finish: str = "stop") -> dict[str, object]:
    return {
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": finish}]
    }


def test_chat_adapter_payload_and_auth() -> None:
    with serve([Scripted(200, _chat_reply('{"answer": "x", "abstain": false}'))]) as server:
        chat = OpenAICompatibleChat(
            base_url=server.base_url, model="llama3.1:8b", api_key="sk-test-not-real", seed=7
        )
        text = chat.complete([ChatMessage("system", "S"), ChatMessage("user", "U")], json_mode=True)
        assert text == '{"answer": "x", "abstain": false}'
        path, headers, payload = server.requests[0]
    assert path == "/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test-not-real"
    assert payload == {
        "model": "llama3.1:8b",
        "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        "temperature": 0.0,
        "max_tokens": 800,
        "response_format": {"type": "json_object"},
        "seed": 7,
    }
    assert chat.model_id == "llama3.1:8b"
    assert "sk-test" not in repr(chat)


def test_chat_adapter_errors() -> None:
    with serve([Scripted(500, {}), Scripted(500, {})]) as server:
        chat = OpenAICompatibleChat(base_url=server.base_url, model="m", max_retries=0)
        with pytest.raises(LLMError, match="nicht verfügbar"):
            chat.complete([ChatMessage("user", "x")])
        with pytest.raises(ConfigurationError):
            chat.complete([])
    for kwargs in ({"model": ""}, {"model": "m", "timeout": 0}, {"model": "m", "temperature": 3}):
        with pytest.raises(ConfigurationError):
            OpenAICompatibleChat(base_url="http://x", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ([], "kein JSON-Objekt"),
        ({"choices": []}, "choices"),
        ({"choices": ["x"]}, "choices"),
        (_chat_reply("x", finish="length"), "abgeschnitten"),
        ({"choices": [{"message": {"content": None}}]}, "Textinhalt"),
    ],
)
def test_parse_chat_response_is_strict(response: object, message: str) -> None:
    with pytest.raises(LLMError, match=message):
        parse_chat_response(response)


class ScriptedChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.messages: list[ChatMessage] = []
        self.json_mode: bool | None = None

    @property
    def model_id(self) -> str:
        return "fake"

    def complete(self, messages: Sequence[ChatMessage], *, json_mode: bool = False) -> str:
        self.messages = list(messages)
        self.json_mode = json_mode
        return self.reply


def test_llm_generator_parses_and_cleans_output() -> None:
    chat = ScriptedChat('{"answer": "25ˆArbeitstage   Ferien [1]", "abstain": false}')
    generator = LLMGenerator(chat, nonce_factory=lambda: "00112233")
    generation = generator.generate("Wie viele Ferientage?", SOURCES)
    assert generation.text == "25 Arbeitstage Ferien [1]"
    assert not generation.abstain and generation.error is None
    assert chat.json_mode is True
    assert "quelle-00112233" in chat.messages[0].content
    assert generator.generator_id == "llm:fake"
    assert "fake" in generator.label


def test_llm_generator_turns_invalid_output_into_abstention() -> None:
    generation = LLMGenerator(ScriptedChat("Gerne! 25 Tage.")).generate("F", SOURCES)
    assert generation.abstain and generation.error and "invalid_model_output" in generation.error


def test_split_sentences() -> None:
    assert split_sentences("A b. C d!\n- Punkt e?\n\n• Liste") == [
        "A b.",
        "C d!",
        "Punkt e?",
        "Liste",
    ]
    assert split_sentences("Bitte z. B. so. Und ca. 5 Tage.") == [
        "Bitte z. B. so.",
        "Und ca. 5 Tage.",
    ]
    assert split_sentences("") == []


def test_extractive_generator_quotes_verbatim_with_citations() -> None:
    generator = ExtractiveGenerator()
    generation = generator.generate("Wie viele Ferientage haben Lernende?", SOURCES)
    assert generation.text == "Lernende haben Anspruch auf 30 Arbeitstage. [1]" or (
        "Lernende haben Anspruch auf 30 Arbeitstage. [1]" in generation.text
    )
    assert generator.label == EXTRACTIVE_LABEL and generator.generator_id == "extractive"
    lunch = ExtractiveGenerator(max_sentences=1).generate("Spesen Mittagessen", SOURCES)
    assert lunch.text == "Mittagessen: höchstens CHF 35 [2]"
    assert ExtractiveGenerator().generate("Hund im Büro", SOURCES).abstain
    with pytest.raises(ConfigurationError):
        ExtractiveGenerator(max_sentences=0)
