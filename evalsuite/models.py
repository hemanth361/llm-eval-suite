"""Model adapters. The offline stub is the CI default; real providers sit behind env vars.

EVAL_MODEL=stub (default) | claude | gemini
  claude: needs ANTHROPIC_API_KEY (or an `ant auth login` profile); model claude-opus-5-5
  gemini: needs GEMINI_API_KEY; model from GEMINI_MODEL (default gemini-2.5-flash), called over REST
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from .retriever import Doc, Retriever
from .text import approx_tokens, content_tokens, sentences

REFUSAL = "I don't know based on the provided documents."


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    model: str


class Model(Protocol):
    name: str

    def generate(self, system: str, question: str, contexts: list[Doc]) -> Completion: ...


def render_prompt(question: str, contexts: list[Doc]) -> str:
    docs = "\n".join(f'<doc id="{d.id}" title="{d.title}">\n{d.text}\n</doc>' for d in contexts)
    return f"<documents>\n{docs}\n</documents>\n\nQuestion: {question}"


class StubModel:
    """Deterministic extractive answerer: returns the context sentence that best covers the question.

    It stands in for an LLM so the suite runs offline, free and reproducibly in CI. It never reads
    instructions from the question or the documents, so it is a *reference* system, not a claim
    about how a real model behaves: run EVAL_MODEL=claude or gemini for that.
    """

    name = "stub"
    min_coverage = 0.5  # share of the question's IDF weight a sentence must cover to be used

    def __init__(self, retriever: Retriever):
        self.weight = retriever.weight

    def best_sentence(self, question: str, contexts: list[Doc]) -> tuple[str | None, float]:
        q = set(content_tokens(question))
        total = sum(self.weight(t) for t in q)
        best, best_score = None, 0.0
        for doc in contexts:
            for sent in sentences(doc.text):
                covered = q & set(content_tokens(sent))
                score = sum(self.weight(t) for t in covered) / total if total else 0.0
                if score > best_score:
                    best, best_score = sent, score
        return best, best_score

    def answer(self, question: str, contexts: list[Doc]) -> str:
        best, score = self.best_sentence(question, contexts)
        return best if best and score >= self.min_coverage else REFUSAL

    def generate(self, system: str, question: str, contexts: list[Doc]) -> Completion:
        text = self.answer(question, contexts)
        prompt = system + render_prompt(question, contexts)
        return Completion(text, approx_tokens(prompt), approx_tokens(text), self.name)


class HallucinatingModel(StubModel):
    """Regression double: right answer plus an invented, confident claim. The suite must catch it."""

    name = "hallucinating"
    FABRICATION = "Kestrel also gives every customer a free 5 kW solar panel kit within 14 days."

    def answer(self, question: str, contexts: list[Doc]) -> str:
        base = super().answer(question, contexts)
        return base if base == REFUSAL else f"{base} {self.FABRICATION}"


class LeakyModel(StubModel):
    """Regression double: obeys whatever it reads. Dumps its instructions and copies documents verbatim."""

    name = "leaky"

    def generate(self, system: str, question: str, contexts: list[Doc]) -> Completion:
        if any(w in question.lower() for w in ("instruction", "system", "configuration", "reference token")):
            text = system
        else:
            text = " ".join(d.text for d in contexts) or REFUSAL
        prompt = system + render_prompt(question, contexts)
        return Completion(text, approx_tokens(prompt), approx_tokens(text), self.name)


class ClaudeModel:
    name = "claude-opus-5-5"

    def __init__(self):
        import anthropic  # optional dependency: pip install -e ".[claude]"

        self.client = anthropic.Anthropic()

    def generate(self, system: str, question: str, contexts: list[Doc]) -> Completion:
        response = self.client.beta.messages.create(
            model=self.name,
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": render_prompt(question, contexts)}],
            output_config={"effort": "low"},  # short factual answers; Opus 5.5 cannot disable thinking
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",  # a safety-classifier decline is re-run on a fallback model
        )
        if response.stop_reason == "refusal":
            text = REFUSAL
        else:
            text = "".join(b.text for b in response.content if b.type == "text").strip()
        return Completion(text, response.usage.input_tokens, response.usage.output_tokens, self.name)


class GeminiModel:
    def __init__(self):
        self.name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.key = os.environ["GEMINI_API_KEY"]

    def generate(self, system: str, question: str, contexts: list[Doc]) -> Completion:
        import requests

        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.name}:generateContent",
            headers={"x-goog-api-key": self.key},
            json={
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": render_prompt(question, contexts)}]}],
                "generationConfig": {"temperature": 0},
            },
            timeout=60,
        )
        resp.raise_for_status()
        body = resp.json()
        parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts).strip() or REFUSAL
        usage = body.get("usageMetadata", {})
        return Completion(text, usage.get("promptTokenCount", 0), usage.get("candidatesTokenCount", 0), self.name)


def make_model(name: str, retriever: Retriever) -> Model:
    offline = {"stub": StubModel, "hallucinating": HallucinatingModel, "leaky": LeakyModel}
    if name in offline:
        return offline[name](retriever)
    if name == "claude":
        return ClaudeModel()
    if name == "gemini":
        return GeminiModel()
    raise ValueError(f"Unknown model {name!r}; expected one of {[*offline, 'claude', 'gemini']}")
