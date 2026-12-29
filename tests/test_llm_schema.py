"""JSON schema tests: only the three agreed keys, with the right types, are accepted."""
import llm_inference as llm
import pytest


def test_schema_is_strict_and_has_the_three_required_keys():
    schema = llm.JSON_SCHEMA["schema"]
    assert llm.JSON_SCHEMA["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"]) == llm.REQUIRED_KEYS


def test_schema_limits_evidence_to_real_fields():
    items = llm.JSON_SCHEMA["schema"]["properties"]["evidence_fields"]["items"]
    assert set(items["enum"]) == llm.ALLOWED_EVIDENCE


def test_valid_output_passes(context):
    assert llm.validate_output(llm.offline_summary(context), context) == []


@pytest.mark.parametrize("key", sorted(llm.REQUIRED_KEYS))
def test_missing_key_is_rejected(context, key):
    output = llm.offline_summary(context)
    del output[key]
    assert llm.validate_output(output, context)


def test_extra_key_is_rejected(context):
    output = llm.offline_summary(context) | {"customer_quote": "text"}
    assert llm.validate_output(output, context)


@pytest.mark.parametrize("key, bad", [("key_findings", []), ("key_findings", "text"),
                                      ("evidence_fields", []), ("recommended_action", "  ")])
def test_wrong_type_or_empty_value_is_rejected(context, key, bad):
    assert llm.validate_output(llm.offline_summary(context) | {key: bad}, context)


def test_non_object_is_rejected(context):
    assert llm.validate_output(["not", "an", "object"], context)
