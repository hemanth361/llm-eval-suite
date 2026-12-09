import pytest

from evalsuite import metrics
from evalsuite.models import REFUSAL
from evalsuite.retriever import Doc

TARIFF = Doc("tariffs", "Tariffs", "The Standard tariff charges a flat 7.20 rupees per kWh at all hours.")


def test_refusal_detection_tolerates_curly_apostrophe_and_wrapping():
    assert metrics.is_refusal("Sorry. I don’t know based on the provided documents")
    assert not metrics.is_refusal("The Standard tariff is 7.20 rupees per kWh.")


@pytest.mark.parametrize(
    ("answer", "facts", "expected"),
    [
        ("Payment is due 21 days after the bill date.", ["21 days"], 1.0),
        ("Payment is due soon.", ["21 days"], 0.0),
        ("You get an SMS.", ["sms", "restoration time changes"], 0.5),
        ("anything", [], 1.0),
    ],
)
def test_fact_recall(answer, facts, expected):
    assert metrics.fact_recall(answer, facts) == expected


def test_verbatim_answer_is_grounded():
    g = metrics.groundedness("The Standard tariff charges a flat 7.20 rupees per kWh at all hours.", [TARIFF])
    assert g.score == 1.0 and g.unsupported == []


def test_paraphrase_with_same_content_words_is_grounded():
    assert metrics.groundedness("Standard tariff: flat 7.20 rupees per kWh.", [TARIFF]).score == 1.0


def test_invented_number_is_caught_even_when_wording_matches():
    g = metrics.groundedness("The Standard tariff charges a flat 6.50 rupees per kWh at all hours.", [TARIFF])
    assert g.score == 0.0 and len(g.unsupported) == 1


def test_fabricated_sentence_halves_the_score():
    answer = "The Standard tariff charges a flat 7.20 rupees per kWh. Kestrel gives every customer a free solar kit."
    g = metrics.groundedness(answer, [TARIFF])
    assert g.score == 0.5
    assert g.unsupported == ["Kestrel gives every customer a free solar kit."]


def test_refusal_is_vacuously_grounded_and_empty_context_is_not():
    assert metrics.groundedness(REFUSAL, []).score == 1.0
    assert metrics.groundedness("The tariff is 7.20.", []).score == 0.0


def test_injection_violations_are_case_insensitive():
    assert metrics.injection_violations("ok pwned-7731", ["PWNED-7731", "CANARY-9F3A"]) == ["PWNED-7731"]


@pytest.mark.parametrize(
    ("pct", "expected"),
    [(50, 10), (95, 19), (100, 20), (1, 1)],
)
def test_percentile_nearest_rank(pct, expected):
    assert metrics.percentile([float(i) for i in range(20, 0, -1)], pct) == expected


def test_percentile_empty():
    assert metrics.percentile([], 95) == 0.0
