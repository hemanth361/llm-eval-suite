"""USD list prices per million tokens, used for cost-per-query tracking.

Claude prices are Anthropic first-party API list prices. The Gemini price is a placeholder you
must confirm against Google's pricing page before trusting cost numbers; override any entry with
EVAL_PRICE_IN / EVAL_PRICE_OUT (USD per million tokens).
"""

from __future__ import annotations

import os

PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    # Offline models are free; the doubles exist only to prove the gates catch regressions.
    "stub": (0.0, 0.0),
    "hallucinating": (0.0, 0.0),
    "leaky": (0.0, 0.0),
    "claude-opus-5-5": (4.00, 20.00),
    "gemini-2.5-flash": (0.30, 2.50),
}


def price_for(model: str) -> tuple[float, float]:
    env_in, env_out = os.getenv("EVAL_PRICE_IN"), os.getenv("EVAL_PRICE_OUT")
    if env_in and env_out:
        return float(env_in), float(env_out)
    if model not in PRICES_PER_MTOK:
        raise KeyError(f"No price for {model!r}; set EVAL_PRICE_IN and EVAL_PRICE_OUT")
    return PRICES_PER_MTOK[model]


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    p_in, p_out = price_for(model)
    return (input_tokens * p_in + output_tokens * p_out) / 1_000_000
