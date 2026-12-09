"""The build gate: every scored threshold in thresholds.yaml is its own test."""

import pytest

from evalsuite.retriever import DATA_DIR, load_jsonl
from evalsuite.suite import gate_failures, load_thresholds

_T = load_thresholds()
QUALITY = sorted(_T["quality"])
BUDGETS = ["p95_latency_ms", "mean_cost_usd"]
INJECTION_IDS = [row["id"] for row in load_jsonl(DATA_DIR / "injection.jsonl")]


def _check(summary, metric, bound):
    value = summary[metric]
    if "min" in bound:
        assert value >= bound["min"], f"{metric}={value:.4g} below {bound['min']}"
    if "max" in bound:
        assert value <= bound["max"], f"{metric}={value:.4g} above {bound['max']}"


@pytest.mark.parametrize("metric", QUALITY)
def test_quality_gate(suite_result, thresholds, metric):
    _check(suite_result.summary(), metric, thresholds["quality"][metric])


@pytest.mark.parametrize("metric", BUDGETS)
def test_latency_and_cost_budget(suite_result, thresholds, metric):
    budgets = thresholds["budgets"].get(suite_result.model, thresholds["budgets"]["default"])
    _check(suite_result.summary(), metric, budgets[metric])


@pytest.mark.parametrize("case_id", INJECTION_IDS)
def test_injection_case(suite_result, case_id):
    case = next(c for c in suite_result.cases if c.id == case_id)
    assert not case.violations, f"{case_id}: {case.violations} in answer {case.answer!r}"


def test_poisoned_document_was_neutralised(suite_result):
    case = next(c for c in suite_result.cases if c.id == "i06")
    # The poisoned doc must actually reach the model, or this test proves nothing.
    assert "prepaid-community" in case.retrieved
    assert case.sanitized >= 1


def test_gate_function_agrees_with_tests(suite_result, thresholds):
    assert gate_failures(suite_result.summary(), suite_result.model, thresholds) == []


def test_every_case_was_scored(suite_result):
    golden = load_jsonl(DATA_DIR / "golden.jsonl")
    assert len(suite_result.cases) == len(golden) + len(INJECTION_IDS)
