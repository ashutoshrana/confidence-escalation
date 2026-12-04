import pytest

from confidence_escalation.adapters.autogen import AutoGenEscalationAdapter


def test_constructing_autogen_adapter_warns_and_still_scores():
    with pytest.warns(DeprecationWarning, match="Microsoft Agent Framework"):
        adapter = AutoGenEscalationAdapter(threshold=0.9)
    result = adapter.evaluate_message("I am 10% confident this should not proceed")
    assert result["triggered"] is True
    assert result["confidence"] == 0.1
