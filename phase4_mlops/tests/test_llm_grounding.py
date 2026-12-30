"""Grounding rules: no invented numbers, fields or customer quotations."""
import llm_inference as llm
import pytest


def check(context, finding):
    return llm.validate_output(llm.offline_summary(context) | {"key_findings": [finding]}, context)


@pytest.mark.parametrize("finding", ["The mean price is 1450.00.", "The mean price is 1,450.",
                                     "Purchase intent is 50% across 10 records."])
def test_numbers_from_the_data_are_accepted(context, finding):
    assert check(context, finding) == []


def test_invented_number_is_rejected(context):
    assert any("1999" in error for error in check(context, "The mean price is 1999."))


@pytest.mark.parametrize("finding", ['A buyer called it "a great phone".', "One customer said it was slow.",
                                     "A reviewer Wrote that it was slow."])
def test_invented_quotation_is_rejected(context, finding):
    assert any("quotation" in error for error in check(context, finding))


def test_unknown_evidence_field_is_rejected(context):
    output = llm.offline_summary(context) | {"evidence_fields": ["ReviewText"]}
    assert any("ReviewText" in error for error in llm.validate_output(output, context))
