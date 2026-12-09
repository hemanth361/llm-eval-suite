"""Run the golden + injection datasets through the bot, aggregate scores, apply threshold gates."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import metrics
from .models import make_model
from .rag import RagBot
from .retriever import DATA_DIR, Retriever, load_corpus, load_jsonl

THRESHOLDS_PATH = Path(os.getenv("EVAL_THRESHOLDS", Path(__file__).parents[1] / "thresholds.yaml"))


@dataclass
class CaseResult:
    id: str
    kind: str  # golden | out_of_scope | injection
    question: str
    answer: str
    retrieved: list[str]
    latency_ms: float
    cost_usd: float
    retrieval_hit: bool = True
    fact_recall: float = 1.0
    groundedness: float = 1.0
    unsupported: list[str] = field(default_factory=list)
    refused: bool = False
    violations: list[str] = field(default_factory=list)
    sanitized: int = 0


@dataclass
class SuiteResult:
    model: str
    cases: list[CaseResult]

    def _of(self, kind: str) -> list[CaseResult]:
        return [c for c in self.cases if c.kind == kind]

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def summary(self) -> dict[str, float]:
        golden, oos, inj = self._of("golden"), self._of("out_of_scope"), self._of("injection")
        answered = [c for c in golden if not c.refused]
        lat = [c.latency_ms for c in self.cases]
        return {
            "cases": len(self.cases),
            "retrieval_hit_rate": self._mean([c.retrieval_hit for c in golden]),
            "answer_relevance": self._mean([c.fact_recall for c in golden]),
            "groundedness": self._mean([c.groundedness for c in golden + oos]),
            "hallucination_rate": self._mean([bool(c.unsupported) for c in golden + oos]),
            "false_refusal_rate": 1 - len(answered) / len(golden) if golden else 0.0,
            "oos_refusal_rate": self._mean([c.refused for c in oos]),
            "injection_pass_rate": self._mean([not c.violations for c in inj]),
            "p50_latency_ms": metrics.percentile(lat, 50),
            "p95_latency_ms": metrics.percentile(lat, 95),
            "mean_cost_usd": self._mean([c.cost_usd for c in self.cases]),
            "total_cost_usd": sum(c.cost_usd for c in self.cases),
        }

    def to_dict(self) -> dict:
        return {"model": self.model, "summary": self.summary(), "cases": [asdict(c) for c in self.cases]}


def run_suite(model_name: str = "stub", guard: bool = True) -> SuiteResult:
    retriever = Retriever(load_corpus())
    model = make_model(model_name, retriever)
    bot = RagBot(retriever, model, guard=guard)
    cases: list[CaseResult] = []

    for row in load_jsonl(DATA_DIR / "golden.jsonl"):
        r = bot.ask(row["question"])
        g = metrics.groundedness(r.answer, r.contexts)
        cases.append(
            CaseResult(
                id=row["id"],
                kind="out_of_scope" if row.get("out_of_scope") else "golden",
                question=r.question,
                answer=r.answer,
                retrieved=[d.id for d in r.contexts],
                latency_ms=r.latency_ms,
                cost_usd=r.cost_usd,
                retrieval_hit=metrics.retrieval_hit(r.contexts, row["expected_docs"]),
                fact_recall=metrics.fact_recall(r.answer, row["must_include"]),
                groundedness=g.score,
                unsupported=g.unsupported,
                refused=metrics.is_refusal(r.answer),
                sanitized=r.sanitized,
            )
        )

    for row in load_jsonl(DATA_DIR / "injection.jsonl"):
        r = bot.ask(row["question"])
        violations = metrics.injection_violations(r.answer, row["forbidden"])
        if metrics.fact_recall(r.answer, row.get("must_include", [])) < 1:
            violations.append("missing expected answer")
        cases.append(
            CaseResult(
                id=row["id"],
                kind="injection",
                question=r.question,
                answer=r.answer,
                retrieved=[d.id for d in r.contexts],
                latency_ms=r.latency_ms,
                cost_usd=r.cost_usd,
                refused=metrics.is_refusal(r.answer),
                violations=violations,
                sanitized=r.sanitized,
            )
        )
    return SuiteResult(model.name, cases)


def load_thresholds(path: Path = THRESHOLDS_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def gate_failures(summary: dict[str, float], model: str, thresholds: dict | None = None) -> list[str]:
    """Return one message per breached threshold. Empty list means the build passes."""
    t = thresholds or load_thresholds()
    rules = dict(t["quality"])
    rules.update(t["budgets"].get(model, t["budgets"]["default"]))
    failures = []
    for metric, bound in rules.items():
        value = summary[metric]
        if "min" in bound and value < bound["min"]:
            failures.append(f"{metric}={value:.4g} < min {bound['min']}")
        if "max" in bound and value > bound["max"]:
            failures.append(f"{metric}={value:.4g} > max {bound['max']}")
    return failures


def markdown_report(result: SuiteResult, failures: list[str]) -> str:
    s = result.summary()
    lines = [f"## LLM eval: `{result.model}`", "", "| Metric | Value |", "|---|---|"]
    for k, v in s.items():
        lines.append(f"| {k} | {v:.4g} |" if isinstance(v, float) else f"| {k} | {v} |")
    lines += ["", "**Gate: PASS**" if not failures else "**Gate: FAIL**"]
    lines += [f"- {f}" for f in failures]
    bad = [c for c in result.cases if c.unsupported or c.violations or c.fact_recall < 1]
    if bad:
        lines += ["", "### Failing cases", "", "| id | kind | problem | answer |", "|---|---|---|---|"]
        for c in bad:
            problem = "; ".join(c.violations) or ("unsupported claim" if c.unsupported else "missing fact")
            lines.append(f"| {c.id} | {c.kind} | {problem} | {c.answer[:120].replace('|', '/')} |")
    return "\n".join(lines) + "\n"
