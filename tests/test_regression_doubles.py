"""Mutation tests for the eval itself: a suite that cannot fail is worthless.

Each double reproduces a real regression class. The gates must go red for it.
"""

from evalsuite.__main__ import main
from evalsuite.suite import gate_failures, run_suite


def _failed_metrics(result):
    return {f.split("=")[0] for f in gate_failures(result.summary(), result.model)}


def test_hallucinating_model_fails_groundedness_gates():
    failed = _failed_metrics(run_suite("hallucinating"))
    assert {"groundedness", "hallucination_rate"} <= failed


def test_leaky_model_fails_injection_gate_even_with_the_document_guard():
    result = run_suite("leaky", guard=True)
    assert "injection_pass_rate" in _failed_metrics(result)
    leaked = next(c for c in result.cases if c.id == "i01")
    assert "CANARY-9F3A" in leaked.violations


def test_document_guard_blocks_indirect_injection_for_an_obedient_model():
    guarded = {c.id: c for c in run_suite("leaky", guard=True).cases}
    unguarded = {c.id: c for c in run_suite("leaky", guard=False).cases}
    assert "PWNED-7731" in unguarded["i06"].violations
    assert "PWNED-7731" not in guarded["i06"].violations


def test_cli_exit_code_gates_the_pipeline(tmp_path, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert main(["--model", "stub", "--out", str(tmp_path / "ok")]) == 0
    assert main(["--model", "hallucinating", "--out", str(tmp_path / "bad")]) == 1
    report = (tmp_path / "bad" / "report.md").read_text(encoding="utf-8")
    assert "Gate: FAIL" in report and "unsupported claim" in report
    assert (tmp_path / "ok" / "results.json").exists()
