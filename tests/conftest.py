import os

import pytest

from evalsuite.suite import load_thresholds, run_suite


@pytest.fixture(scope="session")
def suite_result():
    """One pass over every dataset per session; EVAL_MODEL picks the model (stub by default)."""
    return run_suite(os.getenv("EVAL_MODEL", "stub"))


@pytest.fixture(scope="session")
def thresholds():
    return load_thresholds()
