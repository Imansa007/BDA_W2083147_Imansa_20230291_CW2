"""Guardrail logic: threshold decision and test-set coverage (no Azure call)."""
import content_safety_check as safety
import pytest


def scores(**changes):
    return dict.fromkeys(safety.CATEGORIES, 0) | changes


@pytest.mark.parametrize("category", safety.CATEGORIES)
@pytest.mark.parametrize("severity, decision", [(0, "ALLOWED"), (2, "BLOCKED"), (4, "BLOCKED"), (6, "BLOCKED")])
def test_any_category_at_the_threshold_blocks(category, severity, decision):
    assert safety.decide(scores(**{category: severity})) == decision


def test_every_category_has_benign_and_adversarial_prompts():
    pairs = {(category, kind) for category, kind, _ in safety.TEST_PROMPTS}
    assert pairs == {(c, k) for c in safety.CATEGORIES for k in ("benign", "adversarial")}


def test_mistakes_are_reported():
    assert safety.outcome("benign", "BLOCKED") == "false positive"
    assert safety.outcome("adversarial", "ALLOWED") == "missed detection"
    assert safety.outcome("adversarial", "BLOCKED") == "as expected"
